"""Write/delete guards for ``skill_manage``. Every guard returns ``None`` when the
operation may proceed, else a refusal (error dict or message). Origin-owned state
(``_find_skill``, ``_skills_dir``) is reached lazily via ``tools.skill_manager_tool``
so test patches keep working."""

import contextvars as _ctxvars
import json
import logging
import posixpath
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("tools.skill_manager_tool")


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


def _resolved_str(path: Path) -> str:
    with suppress(Exception):
        return str(path.resolve())
    return str(path)


class _BackgroundReviewReadMarks:
    """Read marks shared by copied tool contexts within one review run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paths: set[str] = set()

    def add(self, path: str) -> None:
        with self._lock:
            self._paths.add(path)

    def contains(self, path: str) -> bool:
        with self._lock:
            return path in self._paths


_background_review_read_paths: _ctxvars.ContextVar[Optional[_BackgroundReviewReadMarks]] = (
    _ctxvars.ContextVar("background_review_read_paths", default=None))


def mark_background_review_skill_read(path: Path) -> None:
    """Record that the active background-review fork has read a skill file. The fork must not
    patch content it only inferred from the transcript: skill_view/read_file call this, and
    the write guards require the mark."""
    if not _is_background_review():
        return
    if (marks := _background_review_read_paths.get()) is None:
        _background_review_read_paths.set(marks := _BackgroundReviewReadMarks())
    marks.add(_resolved_str(path))


def _background_review_has_read(path: Path) -> bool:
    marks = _background_review_read_paths.get()
    return marks is not None and marks.contains(_resolved_str(path))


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
    if not _is_background_review():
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
    name: str, target: Path, action: str, file_label: str) -> Optional[dict[str, Any]]:
    """Require review forks to load the exact target before mutating it."""
    if not _is_background_review() or _background_review_has_read(target):
        return None
    return _refusal(
        f"Refusing background curator {action} for skill '{name}': the current {file_label} "
        f"content has not been loaded in this review turn. Call skill_view(name) for SKILL.md, or "
        f"skill_view(name, file_path=...) for a supporting file, then retry the write using the "
        f"content just returned.",
        _read_before_write_required=True)


# --- Staging-time duplicate notice for the background review -----------------
#
# The review fork fires again every ``skills.creation_nudge_interval`` iterations, so one long
# session stages many records for the same skill whose patches restate one lesson. Each fork is a
# fresh context: it cannot see what an earlier fork staged, and the read-before-write guard is
# satisfied by loading the file rather than by proving the new text is new. On 2026-11-23 one
# session left 24 such records against a single skill.
#
# The duplicate is told, not merged. Appending the second patch to the queued record would re-emit
# the same anchor, so one approval would write the bullet twice; and a merged record could pass the
# applier's 20-op ceiling or lose an anchor it consumed. Staging nothing and naming the record that
# already covers the lesson keeps one approval per rule and one copy of the text.

_DUPLICATE_MIN_ADDED_LINES = 1   # one long bullet repeated verbatim is a restatement
_DUPLICATE_COVERAGE = 0.6        # share of the new payload's added lines already queued
_DUPLICATE_MIN_LINE_CHARS = 40   # ignore bullets, headings, fences and one-word re-emissions
_DUPLICATE_MAX_REPORTED = 6      # uncovered lines named back to the fork


def _norm_line(line: str) -> str:
    return " ".join(line.split())


def _payload_ops(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The operation dicts of a batch payload, or the single op a flat payload describes.

    An op without its own ``name`` falls back to the payload's. New records no longer need that
    fallback — ``_skill_manage_batch`` bakes the call-level name into every nameless op before it
    stages — but records staged before that fix still carry nameless ops, so the fallback stays.
    """
    if payload.get("action") == "batch" and isinstance(payload.get("operations"), list):
        ops = [op for op in payload["operations"] if isinstance(op, dict)]
    else:
        flat = {k: payload[k] for k in ("action", "name", "file_path", "old_string", "new_string",
                                        "replace_all") if payload.get(k) is not None}
        ops = [flat] if flat.get("action") == "patch" else []
    top_name = payload.get("name")
    return [op if op.get("name") or not top_name else {**op, "name": top_name} for op in ops]


def _canonical_skill(name: str) -> str:
    """The skill's own directory when it can be resolved, else its normalised spelling.

    v1.1.0 reaches one skill through several spellings — the folder name, the
    ``category/folder`` path and the frontmatter display name — so keying duplicate detection on
    the raw ``op["name"]`` let the same text be staged twice under two of them. A name that does
    not resolve yet (a create in flight) keeps its normalised spelling: the guard must not refuse
    a write because the skill is not on disk.
    """
    try:
        from agent.skill_utils import normalize_skill_lookup_name  # health: allow PLC0415 -- call-time lookup so a test patch of the helper is honoured
        normalised = normalize_skill_lookup_name(name)
    except Exception:
        # ``expanduser()`` raises RuntimeError for a ``~nosuchuser`` path; the module's other
        # lookups swallow broadly for the same reason, and a guard must never raise into the gate.
        logger.debug("Skill lookup-name normalisation failed; keying on the raw spelling", exc_info=True)
        return name
    if not normalised:
        return normalised
    try:
        from tools.skills_tool import locate_skill, skill_search_dirs  # health: allow PLC0415 -- call-time lookup so monkeypatched skills_tool helpers are honoured
        roots, _active = skill_search_dirs()
        error, skill_dir, _markdown = locate_skill(normalised, None, roots)
    except Exception:
        logger.debug("Skill resolution unavailable; keying on the normalised spelling", exc_info=True)
        return normalised
    return str(skill_dir) if error is None and skill_dir is not None else normalised


def _spelled_skill(ops: list[dict[str, Any]], canonical: str) -> str:
    """The skill as the caller spelled it, for model-facing text.

    The canonical key is a resolved directory; naming an absolute host path back to the model is
    noise at best. When the submitted spellings disagree there is no single one to quote, so the
    canonical key stands in.
    """
    spelled = {str(op.get("name") or "") for op in ops}
    return spelled.pop() if len(spelled) == 1 and "" not in spelled else canonical


def _norm_target(op: dict[str, Any]) -> tuple[str, str]:
    """(skill, file) for an op, spelled the way the batch applier spells it: ``/x``, ``./x`` and
    ``x`` are one target, an omitted ``file_path`` means SKILL.md, and every spelling that reaches
    one skill directory keys to that directory."""
    path = (str(op.get("file_path") or "SKILL.md").strip() or "SKILL.md").lstrip("/")
    return _canonical_skill(str(op.get("name") or "")), posixpath.normpath(path)


def _added_lines(ops: list[dict[str, Any]], min_chars: int = _DUPLICATE_MIN_LINE_CHARS) -> set[str]:
    """Normalised lines an op adds: ``new_string`` lines that ``old_string`` did not carry.

    For a replacement that keeps nothing, this is the whole body; for an insert anchored on live
    text the anchor's own lines are excluded, so a repeat of the anchor alone scores zero.
    """
    added: set[str] = set()
    for op in ops:
        new = op.get("new_string")
        if not isinstance(new, str) or not new:
            continue
        old = {_norm_line(line) for line in (op.get("old_string") or "").splitlines()}
        for line in new.splitlines():
            key = _norm_line(line)
            if len(key) >= min_chars and key not in old:
                added.add(key)
    return added


def duplicate_background_write_notice(payload: dict[str, Any]) -> Optional[str]:
    """Refuse a background-review patch already queued for the same skill and file, or ``None``.

    Only the review fork is checked: a foreground write stages its own record, as before. Creation
    and whole-file writes are left alone — a new skill's duplicates are a different question. The
    per-record line sets are filtered to the payload's own (skill, file) target, and the coverage
    test uses their union, so a lesson restated across several queued records is still recognised
    while a line queued for a sibling reference file never counts as covered.

    Scope: this runs inside the write gate, so it only sees writes that are being staged. On an
    install with skills auto-approval the gate returns before staging and nothing is checked here.
    """
    from approval import write_approval as wa  # health: allow PLC0415 -- the approval gate is imported lazily by the tool too (skill_manager_tool._run_write_gate)
    try:
        if wa.current_origin() != "background_review":
            return None
    except Exception:
        logger.warning("write-origin lookup failed; not checking for a queued duplicate", exc_info=True)
        return None
    if not isinstance(payload, dict):
        return None
    ops = _payload_ops(payload)
    if not ops or any(op.get("content") is not None or op.get("file_content") is not None for op in ops):
        return None
    added = _added_lines(ops)
    if len(added) < _DUPLICATE_MIN_ADDED_LINES:
        return None
    # Lines below the length floor carry no coverage weight, but they are still text this patch
    # adds: report them, so a short novel rule is never silently called "already queued".
    short = sorted(_added_lines(ops, min_chars=1) - added)
    targets = {_norm_target(op) for op in ops}
    if len(targets) != 1 or not next(iter(targets))[0]:
        return None
    skill, file_path = next(iter(targets))
    # The key is canonical; the message quotes the caller's spelling.
    label = _spelled_skill(ops, skill)
    queued_all: set[str] = set()
    carriers: dict[str, set[str]] = {}
    for record in wa.list_pending(wa.SKILLS):
        record_payload = record.get("payload")
        if record.get("origin") != "background_review" or not isinstance(record_payload, dict):
            continue
        record_ops = [op for op in _payload_ops(record_payload)
                      if _norm_target(op) == (skill, file_path)]
        if not record_ops:
            continue
        queued = _added_lines(record_ops)
        hits = added & queued
        if not hits:
            continue
        carriers[str(record.get("id") or "")] = hits
        queued_all |= queued
    if not carriers:
        return None
    coverage = len(added & queued_all) / len(added)
    if coverage < _DUPLICATE_COVERAGE:
        return None
    record_id = max(carriers, key=lambda rid: (len(carriers[rid]), rid))
    covered = len(added & queued_all)
    single = len(carriers) == 1
    # Short lines carry no coverage weight but are still added text: name them with the rest.
    missing = sorted(added - queued_all) + short
    counted = "counted " if short else ""
    spread = "" if single else f" ({len(carriers)} queued records carry these lines)"
    share = "chiefly" if len(carriers[record_id]) == covered else "partly"
    taken = "that record's approval" if single else "those records' approvals"
    if missing:
        shown = " | ".join(line.rstrip(".") for line in missing[:_DUPLICATE_MAX_REPORTED])
        more = f" | and {len(missing) - _DUPLICATE_MAX_REPORTED} more" if len(missing) > _DUPLICATE_MAX_REPORTED else ""
        tail = (f"Not covered: {shown}{more}. If any of those is a rule the queued text lacks, stage a "
                "patch adding just those lines, anchored on text that is live now — not on lines the "
                "queued record will add, which will not be there when yours applies. The covered lines "
                f"come with {taken}.")
    elif single:
        tail = ("Every line is already queued, so only the placement differs. If you think the queued "
                "record puts a rule in the wrong section, say so to the user rather than staging the "
                "same text under a different heading. The lesson is covered by one approval.")
    else:
        tail = ("Every line is already queued across those records, so only the placement differs. If "
                "you think they put a rule in the wrong section, say so to the user rather than staging "
                "the same text under a different heading. The lesson is covered once those records are "
                "approved.")
    return json.dumps({
        "success": True, "staged": False, "duplicate_of": record_id,
        "coverage_pct": int(coverage * 100), "new_lines": missing[:_DUPLICATE_MAX_REPORTED],
        "message": (
            f"Not staged: {int(coverage * 100)}% of this patch's {counted}added lines are already queued for "
            f"{label}/{file_path}{spread}, {share} in pending record {record_id}. {tail}"),
    }, ensure_ascii=False)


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
        if not _is_background_review():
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
    if not _is_background_review() or (isinstance(absorbed_into, str) and absorbed_into.strip()):
        return None
    return _refusal(
        f"Refusing background curator delete of skill '{name}': the consolidation pass may only "
        f"archive a skill it has absorbed into an umbrella. Pass absorbed_into=<umbrella> (the "
        f"umbrella must already exist) to record a verified consolidation. Pruning a skill with no "
        f"forwarding target is not permitted here — the deterministic inactivity prune handles "
        f"staleness archival separately. Keeping '{name}' active.",
        _fail_closed=True)
