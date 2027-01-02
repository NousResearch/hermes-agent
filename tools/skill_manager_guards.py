"""Write/delete guards for ``skill_manage``. Every guard returns ``None`` when the
operation may proceed, else a refusal (error dict or message). Origin-owned state
(``_find_skill``, ``_skills_dir``) is reached lazily via ``tools.skill_manager_tool``
so test patches keep working."""

import contextvars as _ctxvars
import logging
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from utils.files import _file_digest

logger = logging.getLogger("tools.skill_manager_tool")

# Set while replaying an approved write that the background-review fork staged.
_replaying_background_write: _ctxvars.ContextVar[bool] = _ctxvars.ContextVar(
    "replaying_background_write", default=False)


def _refusal(message: str, **extra: Any) -> dict[str, Any]:
    return {"success": False, "error": message, **extra}


def _is_background_review() -> bool:
    """True inside the autonomous curator review fork, and on any lookup failure: every guard keyed
    on this is stricter for the fork, so an unknown origin gets the fork's guards."""
    try:
        from tools.skill_provenance import is_background_review
        return bool(is_background_review())
    except Exception:
        logger.warning("write-origin lookup failed; applying background-review guards", exc_info=True)
        return True


def _background_origin() -> bool:
    """Live review or approved review proposal; never used for read-before-write guards."""
    return _is_background_review() or _replaying_background_write.get()


def _resolved_str(path: Path) -> str:
    with suppress(Exception):
        return str(path.resolve())
    return str(path)


class _BackgroundReviewReadMarks:
    """Read marks shared by copied tool contexts within one review run: path -> digest of the file
    as the review last saw or wrote it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paths: dict[str, str] = {}

    def add(self, path: str, digest: str) -> None:
        with self._lock:
            self._paths[path] = digest

    def get(self, path: str) -> Optional[str]:
        with self._lock:
            return self._paths.get(path)


_background_review_read_paths: _ctxvars.ContextVar[Optional[_BackgroundReviewReadMarks]] = (
    _ctxvars.ContextVar("background_review_read_paths", default=None))


def background_review_digest(path: Path) -> Optional[str]:
    """Digest of ``path`` now, for a review fork to take BEFORE it reads the text; None elsewhere."""
    return _file_digest(path) if _is_background_review() else None


def mark_background_review_skill_read(path: Path, digest: Optional[str] = None) -> None:
    """Record that the active background-review fork has read a skill file, and which version
    (``digest``, else the file as it is now). The fork must not patch content it only inferred
    from the transcript: skill_view/read_file call this, and the write guards require the mark."""
    if not _is_background_review():
        return
    if (marks := _background_review_read_paths.get()) is None:
        _background_review_read_paths.set(marks := _BackgroundReviewReadMarks())
    marks.add(_resolved_str(path), digest or _file_digest(path))


def _background_review_read_digest(path: Path) -> Optional[str]:
    marks = _background_review_read_paths.get()
    return marks.get(_resolved_str(path)) if marks is not None else None


def _background_review_has_read(path: Path) -> bool:
    return _background_review_read_digest(path) is not None


def background_review_wrote(path: Path, before: Optional[str]) -> None:
    """The review's own write becomes the version its next rewrite starts from, provided it had read the
    text it wrote over (``before``): a small patch beside someone's newer edit has not shown it that edit."""
    if before is not None and _background_review_read_digest(path) == before:
        mark_background_review_skill_read(path)


def _reset_background_review_read_marks() -> None:
    """Start a fresh, isolated read set for the current review context."""
    _background_review_read_paths.set(_BackgroundReviewReadMarks())


def _resolved_roots(skill_path: Path):
    """``(resolved skill_path, [(root, resolved_root), ...])`` over every resolvable skills root."""
    from agent.skill_utils import get_all_skills_dirs
    try:
        resolved = skill_path.resolve()
    except OSError:
        resolved = skill_path
    roots = []
    for root in get_all_skills_dirs():
        with suppress(OSError):
            roots.append((root, root.resolve()))
    return resolved, roots


def _containing_skills_root(skill_path: Path) -> Path:
    """Skills root (local or external_dirs) containing ``skill_path``; local dir if none match."""
    from tools import skill_manager_tool as _smt
    resolved, roots = _resolved_roots(skill_path)
    return next((root for root, r in roots if resolved.is_relative_to(r)), _smt._skills_dir())


def _is_path_redirect(path: Path) -> bool:
    """Symlink or (Windows 3.12+) junction — either lets a poisoned tree redirect rmtree outside."""
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return False


def _validate_delete_target(skill_dir: Path) -> Optional[str]:
    """Last-line guard before rmtree: even a poisoned tree must never delete (1) a path outside
    every known skills root, (2) a skills root itself, (3) a symlink/junction (rmtree follows it).

    ``_find_skill`` already restricts ``skill_dir`` to a real ``SKILL.md`` parent discovered by walking the
    skills roots, so the agent cannot inject an arbitrary path the way Kilo Code's HTTP endpoint could
    (their issue 11227: a built-in-skill sentinel resolved to the server cwd and a recursive delete wiped
    the user's entire working directory). This is the matching defense-in-depth for our agent-facing
    ``skill_manage`` delete path: even if discovery or a poisoned tree hands us a bad directory, never
    recursively delete See #11227.
    """
    if _is_path_redirect(skill_dir):
        return (f"Refusing to delete '{skill_dir}': the skill directory is a "
                f"symlink/junction. Remove the link target manually if intended.")
    try:
        skill_dir.resolve()
    except OSError as exc:
        return f"Refusing to delete '{skill_dir}': could not resolve path ({exc})."
    resolved, roots = _resolved_roots(skill_dir)
    for _root, root in roots:
        if resolved == root:
            return (f"Refusing to delete '{skill_dir}': resolves to the skills root "
                    f"itself, which would remove every installed skill.")
        if resolved.is_relative_to(root):
            return None
    return f"Refusing to delete '{skill_dir}': path does not resolve inside any known skills root."


def _is_pinned(name: str, what: str) -> Optional[bool]:
    """skill_usage pinned flag; None (logged at debug) when the record is unreadable."""
    try:
        from tools import skill_usage
        return bool(skill_usage.get_record(name).get("pinned"))
    except Exception:
        logger.debug("%s lookup failed for %s", what, name, exc_info=True)
        return None


def _pinned_guard(name: str) -> Optional[str]:
    """Refusal message if *name* is pinned or essential, else None. Pin only guards DELETION;
    patches/edits stay allowed. ESSENTIAL_SKILLS are permanently pinned (the system prompt
    references them). Best-effort: an unreadable sidecar lets the delete through."""
    try:
        from agent.skill_utils import ESSENTIAL_SKILLS
        if name in ESSENTIAL_SKILLS:
            return (
                f"Skill '{name}' is essential to Hermes (the agent's own "
                f"operating manual referenced by the system prompt) and "
                f"cannot be deleted. Patches and edits are still allowed.")
    except Exception:
        logger.debug("essential-guard lookup failed for %s", name, exc_info=True)
    if _is_pinned(name, "pinned-guard"):
        return (
            f"Skill '{name}' is pinned and cannot be deleted by skill_manage. Ask the user to "
            f"run `hermes curator unpin {name}` if they want to delete it. Patches and edits "
            f"are allowed on pinned skills; only deletion is blocked.")
    return None


def _background_review_delete_guard(name: str, skill_dir: Path) -> Optional[dict[str, Any]]:
    """Refuse autonomous deletes of anything but curator-owned sediment. Content writes are not
    gated by ownership: the review fork exists to improve every skill it learns from, and every
    write is ledgered and reversible, while an archive removes a skill the user relies on."""
    if not _background_origin():
        return None
    refuse = "Refusing background curator delete for"
    if _is_pinned(name, "pinned skill guard"):
        return _refusal(
            f"{refuse} pinned skill '{name}': pinned skills "
            f"are off-limits to autonomous maintenance. Ask the user to run `hermes curator "
            f"unpin {name}` if they want it changed.")
    try:
        from agent.skill_utils import is_external_skill_path
        if is_external_skill_path(skill_dir):
            return _refusal(
                f"{refuse} skill '{name}': the skill lives in skills.external_dirs, which are "
                f"externally owned and read-only to autonomous curation.")
    except Exception:
        logger.debug("external skill guard lookup failed for %s", name, exc_info=True)
    try:
        from tools import skill_usage
        for predicate, label in (
            (skill_usage.is_protected_builtin, "protected built-in"),
            (skill_usage.is_hub_installed, "hub-installed"),
            (skill_usage.is_bundled, "bundled")):
            if predicate(name):
                return _refusal(f"{refuse} {label} skill '{name}'.")
        # Not curator-managed (no `created_by: "agent"`) => user-owned, never archived
        # autonomously. A MISSING record and `created_by: null` must resolve identically:
        # keying on presence let the guard's own bookkeeping flip the verdict (#67140).
        usage_rec = skill_usage.load_usage().get(name)
        if not skill_usage._is_curator_managed_record(usage_rec):
            _detail = (f"created_by={usage_rec.get('created_by')!r}" if isinstance(usage_rec, dict)
                       else "no usage record")
            return _refusal(
                f"{refuse} skill '{name}': the skill is not "
                f"curator-managed ({_detail}). Only curator-managed skills may be archived "
                f"autonomously. Run `hermes curator adopt {name}` to opt it in.")
    except Exception:
        logger.warning("owned skill guard lookup failed for %s", name, exc_info=True)
        return _refusal(
            f"{refuse} skill '{name}': agent ownership could not "
            f"be verified because the provenance record is unavailable or unreadable.")
    return None


def _background_review_read_before_write_guard(
    name: str, target: Path, action: str, file_label: str, old_string: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Require review forks to load the exact target before mutating it, and to load it again before
    replacing or removing text someone changed since. A targeted patch whose ``old_string`` is still
    there word for word needs no second read: it keeps everything around its span. An approximate
    match does, since it could overwrite the newer wording."""
    if not _is_background_review():
        return None
    if (seen := _background_review_read_digest(target)) is not None:
        if seen == _file_digest(target) or _still_has(target, old_string):
            return None
        return _refusal(
            f"Refusing background curator {action} for skill '{name}': {file_label} was changed after this "
            f"review read it, and the write would discard that newer edit. Read it again with skill_view, "
            f"keep what changed, then retry.",
            _read_before_write_required=True)
    return _refusal(
        f"Refusing background curator {action} for skill '{name}': the current {file_label} "
        f"content has not been loaded in this review turn. Call skill_view(name) for SKILL.md, or "
        f"skill_view(name, file_path=...) for a supporting file, then retry the write using the "
        f"content just returned.",
        _read_before_write_required=True)


def _still_has(path: Path, old_string: Optional[str]) -> bool:
    try:
        return bool(old_string) and old_string in path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return False


def _op_file(op: dict[str, Any]) -> Optional[str]:
    """The file an op changes (``""`` = the whole skill folder)."""
    if op.get("action") == "delete":
        return ""
    return "SKILL.md" if op.get("action") in {"create", "edit"} else op.get("file_path") or "SKILL.md"


_ABSENT = "absent"


def _file_version(name: str, file: str) -> tuple[Optional[Path], str]:
    """``(path, version)`` of what a staged op would replace, found the way the write finds it."""
    from tools import skill_manager_tool as _smt  # health: allow PLC0415 -- it imports this module
    if not (found := _smt._find_skill(name) or _smt._orphan_to_restore(name, "write_file", "SKILL.md")):
        return None, _ABSENT
    skill_dir = Path(found["path"])
    if not file:  # running a script leaves __pycache__ behind: not an edit
        return skill_dir, "\n".join(sorted(
            f"{p.relative_to(skill_dir)} {_file_digest(p)}" for p in skill_dir.rglob("*")
            if "__pycache__" not in p.parts and p.is_file()))
    target, err = (skill_dir / file, None) if file == "SKILL.md" else _smt._resolve_supporting_file(
        skill_dir, file, writing=False)
    if err:
        return None, "invalid"
    return target, _file_digest(target) if target.exists() else _ABSENT


def pin_staged_targets(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Record on a skill write about to be staged the version of every file it would change, so
    approval can tell a newer edit from the text the proposal was written against. A review whose own
    read is already out of date is refused here (error dict) instead of staged."""
    pins: list[dict[str, Any]] = []
    for op in payload["operations"] if payload.get("action") == "batch" else [payload]:
        name, file, old = op.get("name") or payload.get("name"), _op_file(op), op.get("old_string")
        if not isinstance(name, str) or not isinstance(file, str):
            continue  # malformed arguments are refused by the write itself on approval
        path, version = _file_version(name, file)
        if file and path is not None and _background_review_read_digest(path) is not None and (
                refusal := _background_review_read_before_write_guard(name, path, op["action"], file, old)):
            return refusal
        pins.append({"name": name, "file": file, "version": version, "old": old})
    payload["replaces"] = pins
    return None


def changed_since_staged(payload: dict[str, Any]) -> list[str]:
    """The files a staged write would change that are no longer as they were when it was staged. A
    targeted patch whose text is still there word for word stays good, so several small approvals apply
    one after another. A record staged before pinning has nothing to compare and replays as it always did."""
    changed = []
    for pin in payload.get("replaces") or ():
        path, version = _file_version(pin["name"], pin["file"])
        if version != pin["version"] and not (path is not None and pin["file"] and _still_has(path, pin["old"])):
            changed.append(f"{pin['name']}/{pin['file']}".rstrip("/"))
    return sorted(set(changed))


def later_writes_follow(payload: dict[str, Any]) -> Callable[[], None]:
    """Call before an approved write, and the result once it succeeded: writes queued after it that were still
    current then expect the files as it left them, so only an edit made since refuses them. A patch whose exact
    text was there is left alone: :func:`changed_since_staged` looks for that text itself."""
    from approval import write_approval as wa  # health: allow PLC0415 -- skill reads import this module too
    queued = wa.list_pending(wa.SKILLS)
    at = next((i for i, record in enumerate(queued) if record["payload"] == payload), len(queued))
    names, current = {pin["name"] for pin in payload.get("replaces") or ()}, []
    for record in queued[at + 1:]:
        for pin in record["payload"].get("replaces") or ():
            if pin["name"] in names:
                path, version = _file_version(pin["name"], pin["file"])
                if version == pin["version"] and not (path is not None and _still_has(path, pin["old"])):
                    current.append((record, pin))

    def follow() -> None:
        for record, pin in current:
            pin["version"] = _file_version(pin["name"], pin["file"])[1]
            wa.update_pending(record)
    return follow


def _locked_guard(name: str, action: str) -> Optional[dict[str, Any]]:
    """Refuse every mutating ``skill_manage`` action on a skill the user locked (``hermes curator
    lock`` / the Desktop lock switch), whoever asks: foreground turns, the background review and the
    curator pass alike. ``create`` is exempt (the collision check already refuses a name that resolves
    anywhere). An unreadable sidecar fails CLOSED for the autonomous passes (silently relaxing a
    lock is the failure this exists to prevent) and open for normal turns, so one corrupt file does
    not freeze every skill edit. Keyed by directory name, so the bare, ``cat/name`` and
    frontmatter-name forms all resolve to the same record."""
    if action == "create" or not name:
        return None
    try:
        from tools import skill_manager_tool as _smt
        from tools import skill_usage
        candidates = {name, Path(name).name}
        if existing := _smt._find_skill(name):
            candidates.add(existing["path"].name)
        locked = next((c for c in candidates if skill_usage.is_locked(c)), None)
    except Exception:
        logger.warning("locked skill guard lookup failed for %s", name, exc_info=True)
        if not _background_origin():
            return None  # a corrupt sidecar must not freeze every skill edit in normal turns
        return _refusal(
            f"Refusing {action} for skill '{name}': its lock state could not be verified because the "
            f"skills/.usage.json sidecar is unreadable. Leave the skill alone and tell the user; they "
            f"can repair the sidecar or move it aside.", _locked=True)
    if locked:
        from tools.skill_lock import skill_refusal
        return _refusal(f"Refusing {action}: {skill_refusal(locked)}", _locked=True)
    return None

def _background_review_preflight(action: str, name: str) -> Optional[dict[str, Any]]:
    """Guards that run on the bare action/name before any handler, for the single-op AND the
    batch path: the content lock (every mutating action) and the ownership delete guard."""
    if (locked := _locked_guard(name, action)) is not None:
        return locked
    if action != "delete":
        return None
    from tools import skill_manager_tool as _smt
    existing = _smt._find_skill(name)
    return _background_review_delete_guard(name, existing["path"]) if existing else None


def _curator_consolidation_delete_guard(
    name: str, absorbed_into: Optional[str]) -> Optional[dict[str, Any]]:
    """Fail closed on unverified deletes during the curator consolidation pass. The fork's only
    legitimate delete is a consolidation declared via ``absorbed_into=<umbrella>`` (existence
    validated in ``_delete_skill``); the deterministic inactivity prune never calls skill_manage,
    so a bare delete here can only be the LLM pass pruning without evidence.

    A delete with no forwarding target — ``absorbed_into`` omitted (``None``) or empty (``""``) — is the
    fail-open behavior reported in #29912: the consolidation pass archived whole clusters of active skills
    with zero verified consolidations (``consolidated_this_run == 0``), leaving active automations pointing
    at names that no longer resolve. Refuse it; keep the skill active.
    """
    if not _background_origin() or (isinstance(absorbed_into, str) and absorbed_into.strip()):
        return None
    return _refusal(
        f"Refusing background curator delete of skill '{name}': the consolidation pass may only "
        f"archive a skill it has absorbed into an umbrella. Pass absorbed_into=<umbrella> (the "
        f"umbrella must already exist) to record a verified consolidation. Pruning a skill with no "
        f"forwarding target is not permitted here — the deterministic inactivity prune handles "
        f"staleness archival separately. Keeping '{name}' active.",
        _fail_closed=True)
