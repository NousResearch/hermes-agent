"""Skill usage telemetry + provenance for the Curator: a sidecar ``~/.hermes/skills/.usage.json`` keyed by
skill name (never frontmatter — keeps telemetry out of user-authored SKILL.md and off bundled/hub skills).
Counter bumps are best-effort (DEBUG-logged failures never break the tool call); writes are atomic under a
cross-process lock. Curator management is an explicit ``created_by: agent`` marker written by skill_manage —
never inferred from location. Lifecycle: active -> stale -> archived (moved to .archive/); ``pinned`` opts
out of auto transitions, orthogonal to state."""

from __future__ import annotations

from hermes_cli.skill_catalog import provenance as catalog_provenance

import errno
import hashlib
import json
import logging
import os
import shutil
import threading
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from hermes_constants import get_hermes_home
from agent import skill_utils
from agent.skill_utils import (
    external_skill_roots, is_excluded_skill_path, is_external_skill_path, iter_installed_skill_mds)
from utils import atomic_write_text
from utils.files import read_regular_text

logger = logging.getLogger(__name__)

# fcntl is Unix-only; on Windows use msvcrt for file locking.
msvcrt = None
try:
    import fcntl
except ImportError:  # pragma: no cover - platform-specific fallback
    fcntl = None
    with suppress(ImportError):
        import msvcrt


STATE_ACTIVE, STATE_STALE, STATE_ARCHIVED = "active", "stale", "archived"
_VALID_STATES = {STATE_ACTIVE, STATE_STALE, STATE_ARCHIVED}

# Load-bearing built-ins (by frontmatter ``name``) the curator must NEVER archive/consolidate regardless of
# ``curator.prune_builtins``, pins or LLM judgment — archiving one breaks its slash command. Keep tiny.
PROTECTED_BUILTIN_SKILLS: set[str] = set()


def is_protected_builtin(skill_name: str) -> bool:
    return skill_name in PROTECTED_BUILTIN_SKILLS


def _skills_dir() -> Path:
    return get_hermes_home() / "skills"


def _usage_file() -> Path:
    return _skills_dir() / ".usage.json"


def _archive_dir() -> Path:
    return _skills_dir() / ".archive"


def _flock(fd, lock: bool) -> None:
    if fcntl:
        return fcntl.flock(fd, fcntl.LOCK_EX if lock else fcntl.LOCK_UN)
    if msvcrt is not None:
        fd.seek(0)
        locking = getattr(msvcrt, "locking", None)
        if callable(locking):
            mode = getattr(msvcrt, "LK_LOCK" if lock else "LK_UNLCK", 0)
            locking(fd.fileno(), mode, 1)


_held_locks = threading.local()  # per thread: flock is NOT re-entrant across separate fds


@contextmanager
def skill_file_lock(lock_path: Path):
    """Exclusive cross-process lock on ``lock_path`` held across a read-modify-write cycle.
    Re-entrant within one thread (a nested acquire of the same path just runs); a no-op
    where neither fcntl nor msvcrt exists."""
    lock_path = Path(lock_path)
    held = getattr(_held_locks, "paths", None)
    if held is None:
        held = _held_locks.paths = set()
    if (fcntl is None and msvcrt is None) or lock_path in held:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if msvcrt and (not lock_path.exists() or lock_path.stat().st_size == 0):
        lock_path.write_text(" ", encoding="utf-8")  # msvcrt needs a non-empty byte range to lock
    with open(lock_path, "r+" if msvcrt else "a+", encoding="utf-8") as fd:
        _flock(fd, True)
        held.add(lock_path)
        try:
            yield
        finally:
            held.discard(lock_path)
            with suppress(OSError, IOError):
                _flock(fd, False)


def _usage_file_lock():
    """Serialize .usage.json read-modify-write cycles across processes."""
    return skill_file_lock(_usage_file().with_suffix(".json.lock"))


def _read_lines(path: Path, fail_log: str) -> list[str]:
    """Stripped, non-empty lines of a small metadata file ([] if missing/unreadable)."""
    if not path.exists():
        return []
    try:
        return [s for s in (line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()) if s]
    except OSError as e:
        logger.debug(fail_log, e)
        return []


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso_timestamp(value: Any) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(str(value)) if value else None
    except (TypeError, ValueError):
        return None
    return parsed.replace(tzinfo=UTC) if parsed and parsed.tzinfo is None else parsed


def latest_activity_at(record: dict[str, Any]) -> Optional[str]:
    """Newest use/view/patch timestamp; ``created_at`` is excluded so never-active skills stay distinguishable."""
    stamps = [(dt, str(raw)) for raw in (record.get(k) for k in ("last_used_at", "last_viewed_at", "last_patched_at"))
              if (dt := _parse_iso_timestamp(raw)) is not None]
    return max(stamps, key=lambda t: t[0])[1] if stamps else None


def _int_or_zero(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _non_negative_int(value: Any) -> int:
    return 0 if isinstance(value, bool) else max(0, _int_or_zero(value))


def activity_count(record: dict[str, Any]) -> int:
    """Total observed use+view+patch events."""
    return sum(_int_or_zero(record.get(key)) for key in ("use_count", "view_count", "patch_count"))


# --- Provenance — which skills are agent-created (and thus eligible for curation) ---
def _read_bundled_names() -> set[str]:
    """Built-in names: ``.bundled_manifest`` ("name:hash" per line) plus the curator suppression list, which
    only ever records built-ins; a pruned built-in whose manifest entry an older sync cleaned after the
    catalog dropped it is still not agent-authored (#95415). Empty if both are missing/unreadable."""
    lines = _read_lines(_skills_dir() / ".bundled_manifest", "Failed to read bundled manifest: %s")
    return {n for n in (line.split(":", 1)[0].strip() for line in lines) if n} | read_suppressed_names()


def _read_hub_installed_names() -> set[str]:
    """Hub-installed names (``.hub/lock.json``) plus the frontmatter name of each in-tree ``install_path``."""
    skills_dir = _skills_dir()
    lock_path = skills_dir / ".hub" / "lock.json"
    if not lock_path.exists():
        return set()
    # The whole walk sits under one handler (BASE semantics): an OSError anywhere — including the
    # per-skill SKILL.md read — logs and yields an empty set rather than a partial one.
    try:
        # errors="replace": hub descriptions can carry Windows-1252 high bytes; a strict read raises
        # UnicodeDecodeError (a ValueError, not caught below) and would 500 the whole /api/skills endpoint.
        data = json.loads(lock_path.read_text(encoding="utf-8-sig", errors="replace"))
        installed = (data.get("installed") or {}) if isinstance(data, dict) else None
        if not isinstance(installed, dict):
            return set()
        names = {str(k) for k in installed}
        paths = (e.get("install_path") for e in installed.values() if isinstance(e, dict))
        for install_path in (p for p in paths if isinstance(p, str) and p.strip()):
            try:  # ValueError: install_path escapes the skills dir
                resolved = (skills_dir / install_path).resolve()
                resolved.relative_to(skills_dir.resolve())
            except (OSError, ValueError):
                continue
            if (resolved / "SKILL.md").exists():
                names.add(read_skill_name(resolved / "SKILL.md", fallback=resolved.name))
        return names
    except (OSError, json.JSONDecodeError) as e:
        logger.debug("Failed to read hub lock file: %s", e)
    return set()


def _prune_builtins_enabled() -> bool:
    """``curator.prune_builtins`` (default False); lazy config import keeps this module importable during update/sync."""
    try:
        from hermes_cli.config import load_config
        cur = load_config().get("curator")
        return bool(cur.get("prune_builtins", False)) if isinstance(cur, dict) else False
    except Exception as e:  # pragma: no cover — best-effort config read
        logger.debug("Failed to read curator.prune_builtins: %s", e)
        return False


def read_suppressed_names() -> set[str]:
    """Built-ins the curator pruned (``.curator_suppressed``); the update-time re-seeder must leave these archived."""
    lines = _read_lines(_skills_dir() / ".curator_suppressed", "Failed to read curator suppression list: %s")
    return {line for line in lines if not line.startswith("#")}


def _toggle_suppressed_name(skill_name: str, *, add: bool) -> None:
    """Add (built-in pruned) or drop (restored) *skill_name* in the suppression list; no-op when unchanged."""
    if not skill_name or (skill_name in (names := read_suppressed_names())) == add:
        return
    (names.add if add else names.discard)(skill_name)
    try:
        atomic_write_text(_skills_dir() / ".curator_suppressed", "\n".join(sorted(names)) + ("\n" if names else ""),
                          tmp_prefix=".curator_suppressed_")
    except Exception as e:
        logger.debug("Failed to write curator suppression list: %s", e, exc_info=True)


def _iter_skill_mds(base: Path, *, local_only: bool) -> Iterator[tuple[str, Path]]:
    """``(frontmatter name, SKILL.md)`` under *base* minus metadata/VCS/venv/cache dirs; *local_only* also skips
    external skill dirs mounted below the tree (curation must not touch them)."""
    roots = external_skill_roots() if local_only else []
    for skill_md in iter_installed_skill_mds(base):
        if not (local_only and is_external_skill_path(skill_md, roots)):
            yield read_skill_name(skill_md, fallback=skill_md.parent.name), skill_md


def _scan_local_skills(keep: Callable[[str, Path, set[str], dict[str, Any]], bool]) -> list[str]:
    """Sorted local skill names passing *keep(name, skill_md, bundled, usage)*; hub/protected names never reach it."""
    if not (base := _skills_dir()).exists():
        return []
    hub, bundled, usage = _read_hub_installed_names(), _read_bundled_names(), load_usage()
    return sorted({name for name, skill_md in _iter_skill_mds(base, local_only=True)
                   if name not in hub and not is_protected_builtin(name) and keep(name, skill_md, bundled, usage)})


def list_agent_created_skill_names() -> list[str]:
    """Curator-manageable skills: ``created_by: agent`` records plus, with ``curator.prune_builtins``, bundled
    built-ins (which never carry a managed record, so the record gate applies only to local skills). Never hub."""
    prune_builtins = _prune_builtins_enabled()  # read once, before the walk
    return _scan_local_skills(
        lambda name, _md, bundled, usage: prune_builtins if name in bundled else _is_curator_managed_record(usage.get(name)))


def list_archived_skill_names() -> list[str]:
    """Recoverable skills in ``.archive/``: canonical names of validated packages only.

    An empty directory left by a ledger rollback is not a recoverable skill, and a
    timestamped generation's directory name is not the skill name."""
    root = _archive_dir()
    if not root.exists():
        return []
    names = set()
    for candidate in root.iterdir():
        if candidate.is_dir() and (candidate / "SKILL.md").is_file():
            name = read_skill_name(candidate / "SKILL.md", fallback=candidate.name)
            if _is_skill_package(candidate, name):
                names.add(name)
    return sorted(names)


def _explicit_skill_name(skill_md: Path) -> Optional[str]:
    """The frontmatter ``name:`` field of a SKILL.md (first 4000 chars), else None."""
    try:
        lines = [line.strip() for line in read_regular_text(skill_md, errors="replace")[:4000].split("\n")]
    except OSError:
        return None
    if "---" not in lines:
        return None
    block = lines[lines.index("---") + 1:]  # frontmatter runs to the closing --- or (truncated) end of text
    block = block[:block.index("---")] if "---" in block else block
    values = (line.split(":", 1)[1].strip().strip("\"'") for line in block if line.startswith("name:"))
    return next((v for v in values if v), None)


def read_skill_name(skill_md: Path, fallback: str) -> str:
    """The frontmatter ``name:`` field of a SKILL.md (first 4000 chars), else *fallback*."""
    return _explicit_skill_name(skill_md) or fallback


def is_agent_created(skill_name: str) -> bool:
    """Neither bundled nor hub-installed (and not only present in an external dir)."""
    return not (is_bundled(skill_name) or is_hub_installed(skill_name)) and (
        _find_skill_dir(skill_name) is not None or _find_external_skill_dir(skill_name) is None)


def is_hub_installed(skill_name: str) -> bool:
    return skill_name in _read_hub_installed_names()


def is_bundled(skill_name: str) -> bool:
    return skill_name in _read_bundled_names()


def _external_read_only_message(skill_name: str) -> str:
    return f"skill '{skill_name}' lives in skills.external_dirs; external skills are read-only to the curator"


def is_curation_eligible(skill_name: str, skill_path: Optional[Path] = None, *,
                         index: Optional[_ProvenanceIndex] = None) -> bool:
    """Agent-created: yes. Bundled: only with ``curator.prune_builtins``. Hub / external-dir / protected built-ins:
    never (external owner).

    ``index`` is the per-report ``_provenance_index()``; without it the local/external check below re-walks
    both trees, which is O(N) per name."""
    if ((skill_path is not None and is_external_skill_path(skill_path)) or is_protected_builtin(skill_name)
            or (skill_name in index.hub if index is not None else is_hub_installed(skill_name))):
        return False
    if index is not None:
        if skill_name in index.bundled:
            return _prune_builtins_enabled()
        return skill_name in index.local or skill_name not in index.external
    if is_bundled(skill_name):
        return _prune_builtins_enabled()
    local_dir = _find_skill_dir(skill_name)
    return not is_external_skill_path(local_dir) if local_dir else _find_external_skill_dir(skill_name) is None


def _is_curator_managed_record(record: Any) -> bool:
    """``created_by`` is a curator-management OPT-IN flag, not proof of authorship (``curator adopt`` flips it);
    the key name is kept because it lives in every user's ``.usage.json``.

    NAMING (issue #67140): the on-disk field is ``created_by``, which reads like provenance but is consumed
    as a **curator-management opt-in policy flag**. The two are not the same question:
    """
    return isinstance(record, dict) and (record.get("created_by") == "agent" or record.get("agent_created") is True)


def is_curator_managed(skill_name: str) -> bool:
    return _is_curator_managed_record(load_usage().get(skill_name))


def list_unmanaged_skill_names() -> list[str]:
    """Curation-ELIGIBLE skills without a provenance marker (pre-``created_by`` records, or foreground creates that
    belong to the user). Invisible to ``curated_report()`` and auto transitions; only ``curator adopt`` hands
    them over — provenance is declared, never inferred from activity."""
    index = _provenance_index()
    # The scan already left out externally owned files, so eligibility needs the name alone.
    return _scan_local_skills(
        lambda name, _md, bundled, usage: name not in bundled and not _is_curator_managed_record(usage.get(name))
        and is_curation_eligible(name, index=index))


def unmanaged_report() -> list[dict[str, Any]]:
    """Rows for :func:`list_unmanaged_skill_names`; ``has_provenance_key`` (False = pre-dates ``created_by``) explains
    WHY, it is not a signal to adopt on."""
    usage = load_usage()
    return [_report_row(n, usage.get(n), has_provenance_key="created_by" in usage.get(n, {}), has_record=n in usage)
            for n in list_unmanaged_skill_names()]


def _adoption_refusals(names: list[str]) -> dict[str, str]:
    """Why each of *names* may not be adopted (absent = adoptable), from one read of the stores."""
    hub, bundled, local = _read_hub_installed_names(), _read_bundled_names(), _local_skill_dirs()
    roots, external = external_skill_roots(), None
    refusals: dict[str, str] = {}
    for name in names:
        if not name:
            refusals[name] = "no skill name given"
        elif is_protected_builtin(name):
            refusals[name] = f"'{name}' is a protected built-in; the curator never manages it"
        elif name in hub:
            refusals[name] = f"'{name}' is hub-installed; its upstream owns it"
        elif name in bundled:  # governed by prune_builtins; stamping created_by=agent would change nothing
            refusals[name] = f"'{name}' is a bundled built-in — it is governed by curator.prune_builtins, not by adoption"
        elif name not in local:
            external = _external_skill_names() if external is None else external
            refusals[name] = (f"'{name}' lives in skills.external_dirs and is read-only to the curator"
                              if name in external else f"skill '{name}' not found")
        elif is_external_skill_path(local[name], roots):
            refusals[name] = _external_read_only_message(name)
    return refusals


def adopt_skills(names: list[str]) -> list[tuple[bool, str]]:
    """User-declared handover: writes the ``created_by: agent`` marker (inactivity clock NOT reset). Refuses hub,
    external, bundled and protected skills. One (ok, message) per name.

    Ownership is read under the usage lock, right before the single save, never taken from the caller's
    earlier listing: a skill can gain an owner while the user is at the confirmation prompt."""
    def _adopt(data: dict[str, dict[str, Any]]) -> tuple[list[tuple[bool, str]], bool]:
        refusals, results, dirty = _adoption_refusals(names), [], False
        for name in names:
            if name in refusals:
                results.append((False, refusals[name]))
            elif _is_curator_managed_record(data.get(name)):
                results.append((True, f"'{name}' is already curator-managed"))
            else:
                data.setdefault(name, _empty_record())["created_by"] = "agent"
                results.append((True, f"adopted '{name}' into curator management"))
                dirty = True
        return results, dirty
    results = _locked_update(f"{len(names)} skill(s)", _adopt, "skill_usage.adopt_skills(%s) failed: %s")
    if results is None:  # nothing landed (damaged or unwritable sidecar); refusals keep their own reason
        refusals = _adoption_refusals(names)
        results = [(False, refusals.get(n, f"could not mark '{n}' as curator-managed")) for n in names]
    return results


def adopt_skill(skill_name: str) -> tuple[bool, str]:
    """:func:`adopt_skills` for one name."""
    return adopt_skills([skill_name])[0]


# --- Sidecar I/O ---
def _empty_record() -> dict[str, Any]:
    return {"created_by": None, "use_count": 0, "view_count": 0, "last_used_at": None, "last_viewed_at": None,
            "patch_count": 0, "patch_generation": 0, "last_reused_patch_generation": 0, "last_patched_at": None,
            "created_at": _now_iso(), "state": STATE_ACTIVE, "pinned": False, "archived_at": None,
            # Where the skill lived (relative to skills/) when archived, so restore can put it back
            # in its category instead of flattening it to the top level (#173170); None = unknown/legacy.
            "archived_from": None,
            # The archive generation (path under .archive/) that archived_from belongs to, plus the
            # origin of every generation still on disk. Origin is generation-scoped, never name-scoped:
            # two same-name archives from different categories must not cross-restore (#173187 review).
            "archived_generation": None, "archive_generations": {},
            # Durable receipt for an archive/restore relocation that has not settled yet. Written
            # before the move; cleared only by the acknowledged terminal commit (or a verified abort).
            "interrupted_relocation": None,
            # When the curator first anchored this skill's inactivity clock (seed or re-anchor); None = never seen.
            "first_seen_at": None}


def _backfilled(rec: Any) -> dict[str, Any]:
    """*rec* with every missing default key appended (a fresh record when not a dict)."""
    if not isinstance(rec, dict):
        return _empty_record()
    return {**rec, **{k: v for k, v in _empty_record().items() if k not in rec}}


def _report_row(name: str, raw: Any, **extra: Any) -> dict[str, Any]:
    row = {"name": name, **_backfilled(raw), **extra}
    row.update(last_activity_at=latest_activity_at(row), activity_count=activity_count(row))
    return row


def _load_usage_strict() -> dict[str, dict[str, Any]]:
    """The map, raising on an UNREADABLE sidecar (a missing file is still {}); non-dict values dropped.
    A top-level value that is not an object is damage too, not "no records"."""
    path = _usage_file()
    data = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} holds a JSON {type(data).__name__}, not an object")
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def load_usage() -> dict[str, dict[str, Any]]:
    """The whole .usage.json map (non-dict values dropped); {} on missing/corrupt."""
    try:
        return _load_usage_strict()
    except (OSError, ValueError) as e:  # json.JSONDecodeError subclasses ValueError
        logger.debug("Failed to read %s: %s", _usage_file(), e)
        return {}


def save_usage(data: dict[str, dict[str, Any]]) -> bool:
    """Write the usage map atomically; True when it committed."""
    path = _usage_file()
    try:
        atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False),
                          tmp_prefix=".usage_", create_mode=0o600)
        return True
    except Exception as e:
        logger.debug("Failed to write %s: %s", path, e, exc_info=True)
        return False


def get_record(skill_name: str) -> dict[str, Any]:
    """The (backfilled) record for *skill_name*; fresh defaults if missing."""
    return _backfilled(load_usage().get(skill_name))


def _locked_update(skill_name: str, op: Callable[[dict[str, dict[str, Any]]], tuple[Any, bool]], fail_log: str,
                   guard: Optional[Callable[[], bool]] = None) -> Any:
    """*op(data) -> (result, dirty)* under the file lock, saving only when dirty; *guard* runs before locking.
    None when the guard failed, the save did not land, or anything raised (DEBUG-logged via *fail_log*).
    The read is strict: saving over a damaged record would erase the user's locks with it (#147986)."""
    try:
        if guard is not None and not guard():
            return None
        with _usage_file_lock():
            data = _load_usage_strict()
            result, dirty = op(data)
            return None if dirty and not save_usage(data) else result
    except Exception as e:
        logger.debug(fail_log, skill_name, e, exc_info=True)
        return None


def seed_record_if_missing(skill_name: str) -> None:
    """Baseline record for a curation-eligible skill so its inactivity clock starts at first sight, not epoch."""
    if skill_name and is_curation_eligible(skill_name):
        # The load already dropped non-dict values, so "missing" == key absent; dirty only when inserted.
        def _seed(data):
            return None, skill_name not in data and data.setdefault(skill_name, {**_empty_record(), "first_seen_at": _now_iso()}) is not None
        _locked_update(skill_name, _seed, "skill_usage.seed_record_if_missing(%s) failed: %s")


def reanchor_clock(skill_name: str) -> None:
    """Start a skill's inactivity clock NOW, once. Telemetry writes a record the moment a bundled skill is
    seeded, so by the curator's first sight ``created_at`` can be months old and every never-used built-in
    goes stale on that first pass (#79295); ``first_seen_at`` marks the clock as anchored so later runs age
    it normally. A record the bug already marked stale is reactivated — the staleness was the artifact."""
    def _apply(rec: dict[str, Any]) -> None:
        rec["created_at"] = rec["first_seen_at"] = _now_iso()
        if rec.get("state") == STATE_STALE:
            rec["state"] = STATE_ACTIVE
    _mutate(skill_name, _apply)


def _mutate(skill_name: str, mutator, *, require_curation_eligible: bool = False) -> Any:
    """Load, apply *mutator(record)* in place, save; the mutator result (None if nothing landed). Telemetry is
    recorded for ANY skill; lifecycle mutators pass ``require_curation_eligible=True`` (never write onto unmanaged)."""
    if not skill_name:
        return None
    return _locked_update(skill_name, lambda data: (mutator(data.setdefault(skill_name, _empty_record())), True),
                          "skill_usage._mutate(%s) failed: %s",
                          (lambda: is_curation_eligible(skill_name)) if require_curation_eligible else None)


def _set_field(skill_name: str, key: str, value: Any) -> bool:
    """Curation-gated single-field write; True only when the write landed."""
    return bool(_mutate(skill_name, lambda rec: rec.update({key: value}) or True, require_curation_eligible=True))


def _bump(rec: dict[str, Any], count_key: str, ts_key: str) -> None:
    rec[count_key] = _non_negative_int(rec.get(count_key)) + 1
    rec[ts_key] = _now_iso()


def telemetry_provenance(skill_name: str, record: Optional[dict[str, Any]] = None) -> str:
    """Bounded provenance label for shared skill metrics."""
    if is_hub_installed(skill_name) or is_bundled(skill_name):
        return "installed"
    if ":" in skill_name:
        with suppress(Exception):
            from hermes_cli.plugins import get_plugin_manager
            if get_plugin_manager().find_plugin_skill(skill_name) is not None:
                return "installed"
    if label := {"installed": "installed", "agent": "agent_created"}.get(
            record.get("created_by") if isinstance(record, dict) else None):
        return label
    if _find_external_skill_dir(skill_name) is not None:
        return "external"
    return "local" if _find_skill_dir(skill_name) is not None or isinstance(record, dict) else "unknown"


def _emit_skill_lifecycle(skill_name: str, action: str, *, record: Optional[dict[str, Any]] = None,
                          task_id: Optional[str] = None, session_id: Optional[str] = None) -> None:
    """Best-effort lifecycle hook after an authoritative state change; facts absent from *record* go as None."""
    facts = record or {}
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook
        if has_hook("on_skill_lifecycle"):
            invoke_hook("on_skill_lifecycle", action=action, skill_name=skill_name,
                        provenance=telemetry_provenance(skill_name, record), task_id=task_id or "",
                        session_id=session_id or "", use_count=facts.get("use_count"), reused=facts.get("reused"),
                        reuse_after_patch=facts.get("reuse_after_patch"))
    except Exception:
        logger.debug("skill_usage lifecycle hook failed for %s/%s", skill_name, action, exc_info=True)


def _mutate_and_emit(skill_name: str, action: str, mutator: Callable[[dict[str, Any]], dict[str, Any]],
                     **hook_kwargs: Any) -> None:
    """``_mutate`` then emit *action* with the mutator's facts as the record — only if the write landed."""
    if isinstance(facts := _mutate(skill_name, mutator), dict):
        _emit_skill_lifecycle(skill_name, action, record=facts, **hook_kwargs)


# --- Counter bumps — telemetry for ALL skills regardless of provenance (observability only) ---
def bump_view(skill_name: str) -> None:
    _mutate(skill_name, lambda rec: _bump(rec, "view_count", "last_viewed_at"))


def bump_use(skill_name: str, *, viewed: bool = False, task_id: Optional[str] = None,
             session_id: Optional[str] = None) -> None:
    """Skill actively used (loaded into the prompt path / referenced from an assistant turn).
    *viewed* also counts a view in the same locked write, instead of a separate :func:`bump_view`."""
    def _apply(rec: dict[str, Any]) -> dict[str, Any]:
        if viewed:
            _bump(rec, "view_count", "last_viewed_at")
        uses = _non_negative_int(rec.get("use_count"))
        gen = _non_negative_int(rec.get("patch_generation"))
        last_reused = min(_non_negative_int(rec.get("last_reused_patch_generation")), gen)
        reuse_after_patch = uses > 0 and gen > last_reused
        rec.update(use_count=uses + 1, last_used_at=_now_iso(), patch_generation=gen,
                   last_reused_patch_generation=gen if reuse_after_patch else last_reused)
        return {"created_by": rec.get("created_by"), "use_count": uses + 1, "reused": uses > 0,
                "reuse_after_patch": reuse_after_patch}
    _mutate_and_emit(skill_name, "loaded", _apply, task_id=task_id, session_id=session_id)


def bump_patch(skill_name: str, *, action: str = "patch", task_id: Optional[str] = None,
               session_id: Optional[str] = None) -> None:
    """Called from skill_manage (patch/edit)."""
    def _apply(rec: dict[str, Any]) -> dict[str, Any]:
        _bump(rec, "patch_count", "last_patched_at")
        rec["patch_generation"] = _non_negative_int(rec.get("patch_generation")) + 1
        return {"created_by": rec.get("created_by")}
    _mutate_and_emit(skill_name, "patched" if action == "patch" else "edited", _apply, task_id=task_id,
                     session_id=session_id)


def record_created(skill_name: str, *, agent_created: bool, task_id: Optional[str] = None,
                   session_id: Optional[str] = None) -> None:
    """Persist creation provenance and emit a create fact; the record is reset (a create is a new logical skill).

    Foreground creates (``agent_created=False`` — e.g. ``/learn`` at the user's request) are stamped
    ``created_by="learn"``: a learning-signal marker, NOT the curator-management opt-in (``"agent"``),
    so /journey can show user-taught skills without handing them to autonomous curation.
    """
    def _apply(rec: dict[str, Any]) -> dict[str, Any]:
        # Archived generations still on disk keep their origin binding across a re-create;
        # dropping it would make a later restore guess between generations.
        preserved = {k: rec.get(k) for k in ("archive_generations", "interrupted_relocation") if rec.get(k)}
        rec.clear()
        rec.update(_empty_record(), created_by="agent" if agent_created else "learn", **preserved)
        return {"created_by": rec["created_by"]}
    _mutate_and_emit(skill_name, "created", _apply, task_id=task_id, session_id=session_id)


def record_installed(skill_name: str) -> None:
    """Record a successful Skills Hub install without exporting its name."""
    def _apply(rec: dict[str, Any]) -> dict[str, Any]:
        rec.update(created_by="installed", state=STATE_ACTIVE, archived_at=None)
        return {"created_by": "installed"}
    _mutate_and_emit(skill_name, "installed", _apply)


def mark_agent_created(skill_name: str) -> None:
    """Opt a skill into curator management — the only thing that makes it eligible for automatic curation."""
    _set_field(skill_name, "created_by", "agent")


def set_state(skill_name: str, state: str) -> None:
    """Set lifecycle state (no-op if invalid / unmanageable). Emits archived/stale/restored; active<-stale is silent."""
    if state not in _VALID_STATES:
        logger.debug("set_state: invalid state %r for %s", state, skill_name)
        return

    def _apply(rec: dict[str, Any]) -> dict[str, Any]:
        previous = rec.get("state")
        if previous != state:
            rec["state"] = state
            if state != STATE_STALE:
                rec["archived_at"] = _now_iso() if state == STATE_ARCHIVED else None
        return {"changed": previous != state, "created_by": rec.get("created_by"), "previous_state": previous}
    facts = _mutate(skill_name, _apply, require_curation_eligible=True)
    if isinstance(facts, dict) and facts["changed"]:
        restored = state == STATE_ACTIVE and facts["previous_state"] == STATE_ARCHIVED
        action = "restored" if restored else {STATE_ARCHIVED: "archived", STATE_STALE: "stale"}.get(state)
        if action is not None:
            _emit_skill_lifecycle(skill_name, action, record=facts)


def set_pinned(skill_name: str, pinned: bool) -> bool:
    """False when the write did not land (not curation-eligible).

    (skill not curation-eligible), True on success — so callers can report failure instead of a false
    success (issue #92993).
    """
    return _set_field(skill_name, "pinned", bool(pinned))


def set_locked(skill_name: str, locked: bool) -> bool:
    """User declaration (``hermes curator lock``) that the autonomous passes — background review and
    curator — must not change this skill's content. NOT curation-gated: hand-written, bundled and
    hub skills can all be locked; archival eligibility is the separate ``pinned`` axis. True when
    the write landed."""
    return bool(_mutate(skill_name, lambda rec: rec.update({"locked": bool(locked)}) or True))


def is_locked(skill_name: str) -> bool:
    """``locked`` flag of *skill_name*. Strict on purpose: a corrupt or unreadable sidecar RAISES
    instead of reading as "unlocked" (``load_usage`` returns {} there), so the write guard can fail
    closed rather than silently relax a lock the user set."""
    return bool(_load_usage_strict().get(skill_name, {}).get("locked"))


def locked_skill_names(strict: bool = False) -> list[str]:
    """Names carrying ``locked: true``. Best-effort by default (a corrupt sidecar reads as []), because
    listings and curator rows must not break; *strict* re-raises instead, for the write guards, which
    cannot read an unknown lock set as "nothing is locked" (#147986)."""
    data = _load_usage_strict() if strict else load_usage()
    return sorted(name for name, rec in data.items() if rec.get("locked"))


def forget(skill_name: str) -> None:
    if skill_name:
        _locked_update(skill_name, lambda d: (None, d.pop(skill_name, None) is not None), "skill_usage.forget(%s) failed: %s")


# --- Archive / restore ---
# A relocation is settled only when the filesystem move AND the usage-record commit
# (state + generation-scoped origin) both land. A durable receipt is written before
# the move, so a crash, a partial cross-device delete, or a failed terminal commit
# leaves a recoverable operation instead of two ambiguous copies (#173187 review).


def _is_skill_package(root: Path, skill_name: str, bound_origin: Any = None) -> bool:
    """True when *root* is a usable package for *skill_name*: a SKILL.md whose canonical
    frontmatter name matches. A nameless SKILL.md counts only when the directory (or the
    bound origin it was archived from) carries the name — an empty rollback directory
    or another skill's package never does."""
    try:
        if not root.is_dir() or not (root / "SKILL.md").is_file():
            return False
    except OSError:
        return False
    explicit = _explicit_skill_name(root / "SKILL.md")
    if explicit is not None:
        return explicit == skill_name
    origin_name = PurePosixPath(bound_origin).name if isinstance(bound_origin, str) else None
    return root.name == skill_name or origin_name == skill_name


def _package_manifest(root: Path) -> dict[str, tuple]:
    """``{relative posix path: (kind, payload)}`` for every entry under *root*.

    Files hash by content, symlinks by target; used to prove a cross-device copy is
    exact before the source is deleted, and to tell a partial remainder (a subset of
    the complete copy) from a genuinely different copy during recovery."""
    manifest: dict[str, tuple] = {}
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        dirs.sort()
        kept = []
        for name in dirs:
            path = current_path / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                manifest[rel] = ("symlink", os.readlink(path))
            else:
                manifest[rel] = ("dir",)
                kept.append(name)
        dirs[:] = kept
        for name in sorted(files):
            path = current_path / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                manifest[rel] = ("symlink", os.readlink(path))
            elif path.is_file():
                manifest[rel] = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
            else:
                manifest[rel] = ("other",)
    return manifest


def _is_subset(partial: dict[str, tuple], complete: dict[str, tuple]) -> bool:
    return all(complete.get(rel) == entry for rel, entry in partial.items())


def _sync_package(source: Path, dest: Path) -> None:
    """Copy every entry *dest* is missing (or holds differently) from *source*, then
    verify the two packages are identical. Raises on any failure."""
    source_manifest = _package_manifest(source)
    dest.mkdir(parents=True, exist_ok=True)
    for rel, entry in sorted(source_manifest.items()):
        parts = PurePosixPath(rel).parts
        origin, target = source.joinpath(*parts), dest.joinpath(*parts)
        if entry[0] == "dir":
            target.mkdir(parents=True, exist_ok=True)
        elif entry[0] == "symlink":
            if target.is_symlink() and os.readlink(target) == entry[1]:
                continue
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(entry[1])
        elif entry[0] == "file":
            if (target.is_file() and not target.is_symlink()
                    and hashlib.sha256(target.read_bytes()).hexdigest() == entry[1]):
                continue
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.is_symlink():
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, target)
        else:
            raise OSError(f"unsupported package entry: {origin}")
    if _package_manifest(dest) != source_manifest:
        raise OSError(f"package at {dest} does not match {source} after sync")


def _is_empty_dir(path: Path) -> bool:
    """A directory holding no files or symlinks (empty subdirectories only) — the shape
    a ledger rollback leaves behind. Never a skill package, safe to reuse the slot."""
    return (path.is_dir() and not path.is_symlink()
            and not any(p.is_file() or p.is_symlink() for p in path.rglob("*")))


def _remove_tree(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)


def _move_package(src: Path, dest: Path, action: str) -> tuple[bool, str, bool]:
    """Move *src* to *dest*; ``(ok, message, interrupted)``.

    Only a cross-device (EXDEV) rename failure falls back to copy-then-delete; any
    other failure stops with the source untouched. The copy is verified exact before
    the source is deleted. If deleting the source fails part-way, the source is
    restored from the complete copy and verified before the copy is dropped — the
    destination is never deleted while it might hold the only complete package.
    ``interrupted`` means both copies remain and the caller's receipt must be kept
    for reconciliation."""
    try:
        src.rename(dest)
        return True, "", False
    except OSError as e:
        if e.errno != errno.EXDEV:
            return False, f"failed to {action}: {e}", False
    try:
        shutil.copytree(src, dest, symlinks=True)
    except Exception as copy_e:
        try:
            if dest.exists() or dest.is_symlink():
                _remove_tree(dest)
        except Exception as cleanup_e:
            return False, (f"failed to {action}: {copy_e}; partial copy at {dest} "
                           f"could not be removed: {cleanup_e}"), True
        return False, f"failed to {action}: {copy_e}", False
    try:
        if _package_manifest(src) != _package_manifest(dest):
            raise OSError("cross-device copy does not match the source")
    except Exception as verify_e:
        try:
            _remove_tree(dest)
        except Exception as cleanup_e:
            return False, (f"failed to {action}: {verify_e}; unverified copy at {dest} "
                           f"could not be removed: {cleanup_e}"), True
        return False, f"failed to {action}: {verify_e}; source kept intact", False
    try:
        _remove_tree(src)
    except Exception as delete_e:
        try:
            if not _is_subset(_package_manifest(src), _package_manifest(dest)):
                raise OSError("the remaining source no longer matches the complete copy")
            _sync_package(dest, src)
            _remove_tree(dest)
        except Exception as rollback_e:
            return False, (f"failed to {action}: copied to {dest} but could not remove {src}: "
                           f"{delete_e}; rollback incomplete ({rollback_e}); both copies kept"), True
        return False, (f"failed to {action}: copied to {dest} but could not remove {src}: "
                       f"{delete_e}; source restored intact, retry when it is no longer in use"), False
    return True, "", False


def _commit_record(skill_name: str, apply: Callable[[dict[str, Any]], None]) -> bool:
    """Apply *apply* to the usage record in one acknowledged save; True only when it landed."""
    return _locked_update(
        skill_name,
        lambda data: (apply(data.setdefault(skill_name, _empty_record())) or True, True),
        "skill_usage relocation commit failed for %s: %s") is True


def _generations(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("archive_generations")
    return dict(raw) if isinstance(raw, dict) else {}


def _generation_origin(record: dict[str, Any], generation: str) -> Any:
    entry = _generations(record).get(generation)
    return entry.get("archived_from") if isinstance(entry, dict) else None


def _validated_relative_path(raw: Any, *, archive: bool = False) -> Optional[Path]:
    """A stored relative path under ``skills/`` (or under ``.archive/`` when *archive*),
    else None — a tampered value must never relocate a skill outside the tree."""
    if not isinstance(raw, str) or not raw or "\\" in raw or "\0" in raw:
        return None
    parts = PurePosixPath(raw).parts
    if PurePosixPath(raw).is_absolute() or not parts or ".." in parts or "." in parts or ":" in parts[0]:
        return None
    if archive:
        if parts[0] != ".archive" or len(parts) < 2:
            return None
    elif ".archive" in parts:
        return None
    return _skills_dir().joinpath(*parts)


def _origin_dest(raw: Any) -> Optional[Path]:
    return _validated_relative_path(raw)


def _archived_from_dest(skill_name: str) -> Optional[Path]:
    """Original location recorded for the bound archive generation; None for legacy
    archives or a value that is not a plain relative path inside ``skills/``."""
    return _origin_dest(get_record(skill_name).get("archived_from"))


def _relative_to_skills(path: Path) -> Optional[str]:
    try:
        return path.relative_to(_skills_dir()).as_posix()
    except ValueError:
        return None


def _validated_receipt(skill_name: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """The interrupted-relocation receipt, validated; ``(receipt, error)``."""
    raw = get_record(skill_name).get("interrupted_relocation")
    if raw is None:
        return None, None
    invalid = (None, f"the interrupted relocation record for '{skill_name}' is invalid; "
                     "refusing to guess how to reconcile it")
    if not isinstance(raw, dict):
        return invalid
    action, generation, origin = raw.get("action"), raw.get("generation"), raw.get("archived_from")
    src = _validated_relative_path(raw.get("source"), archive=(action == "restore"))
    dest = _validated_relative_path(raw.get("destination"), archive=(action == "archive"))
    archive_path = src if action == "restore" else dest
    if (action not in ("archive", "restore") or src is None or dest is None
            or not isinstance(generation, str) or archive_path is None
            or _relative_to_skills(archive_path) != f".archive/{generation}"
            or (origin is not None and _origin_dest(origin) is None)):
        return invalid
    return {**raw, "source_path": src, "destination_path": dest}, None


def _terminal_apply(action: str, generation: str, origin: Any, archived_at: Any):
    """The acknowledged settlement: state, generation and origin in one save."""
    def apply(rec: dict[str, Any]) -> None:
        generations = _generations(rec)
        if action == "archive":
            generations[generation] = {"archived_from": origin, "archived_at": archived_at}
            rec.update(state=STATE_ARCHIVED, archived_at=archived_at, archived_from=origin,
                       archived_generation=generation, archive_generations=generations,
                       interrupted_relocation=None)
        else:
            generations.pop(generation, None)
            rec.update(state=STATE_ACTIVE, archived_at=None, archived_from=None,
                       archived_generation=None, archive_generations=generations,
                       interrupted_relocation=None)
    return apply


def _abort_apply(receipt: dict[str, Any]):
    """Clear the receipt after a verified abort, restoring the previous generation binding."""
    def apply(rec: dict[str, Any]) -> None:
        if receipt["action"] == "archive":
            generations = _generations(rec)
            previous_entry = receipt.get("previous_generation_entry")
            if isinstance(previous_entry, dict):
                generations[receipt["generation"]] = previous_entry
            else:
                generations.pop(receipt["generation"], None)
            rec.update(archived_from=receipt.get("previous_archived_from"),
                       archived_generation=receipt.get("previous_archived_generation"),
                       archive_generations=generations)
        rec["interrupted_relocation"] = None
    return apply


def _suppression_toggled(skill_name: str, action: str) -> bool:
    return action == "restore" or is_bundled(skill_name)


def _set_suppression(skill_name: str, action: str) -> bool:
    """Apply the suppression-list side effect and verify it landed."""
    if not _suppression_toggled(skill_name, action):
        return True
    _toggle_suppressed_name(skill_name, add=(action == "archive"))
    return (skill_name in read_suppressed_names()) == (action == "archive")


def _record_relocation_ledger(ledger: Any, before: Any, action: str, skill_name: str,
                              dest: Path, generation: str, origin: Any, *, recovered: bool = False) -> None:
    if ledger is None:
        return
    evidence: dict[str, Any] = {"generation": generation, "archived_from": origin}
    if recovered:
        evidence["recovered_interrupted_relocation"] = True
    with suppress(Exception):
        ledger.record_mutation(action, skill_name, before=before or [], after_root=dest, evidence=evidence)


def _ledger_module() -> Any:
    try:
        from tools import skill_ledger
        return skill_ledger
    except Exception:
        return None


def _emit_relocation(skill_name: str, action: str, previous_state: Any) -> None:
    terminal = STATE_ARCHIVED if action == "archive" else STATE_ACTIVE
    if previous_state != terminal:
        _emit_skill_lifecycle(skill_name, "archived" if action == "archive" else "restored",
                              record={"created_by": get_record(skill_name).get("created_by")})


def _relocate(src: Path, dest: Path, skill_name: str, action: str, generation: str,
              origin: Any, **capture_kwargs: Any) -> tuple[bool, str]:
    """Move *src* to *dest* and settle it: receipt first, then the move, then one
    acknowledged usage commit binding state + generation + origin. A failed commit
    compensates the move back; a failed compensation keeps the receipt so the next
    archive/restore reconciles the known copies instead of guessing."""
    record = get_record(skill_name)
    archived_at = _now_iso() if action == "archive" else record.get("archived_at")
    receipt = {
        "version": 1, "action": action,
        "source": _relative_to_skills(src), "destination": _relative_to_skills(dest),
        "generation": generation, "archived_from": origin, "archived_at": archived_at,
        "previous_state": record.get("state"),
        "previous_archived_generation": record.get("archived_generation"),
        "previous_archived_from": record.get("archived_from"),
        "previous_generation_entry": _generations(record).get(generation),
    }
    ledger = _ledger_module()
    ledger_before = None
    if ledger is not None:
        with suppress(Exception):
            ledger_before = ledger.capture_before(src, **capture_kwargs)
    suppressed_before = skill_name in read_suppressed_names()

    def compensate(reason: str) -> tuple[bool, str]:
        if _suppression_toggled(skill_name, action):
            _toggle_suppressed_name(skill_name, add=suppressed_before)
        ok, msg, _interrupted = _move_package(dest, src, "rollback")
        if ok and _is_skill_package(src, skill_name, origin):
            note = "" if _commit_record(skill_name, _abort_apply(receipt)) else (
                "; the recovery receipt could not be cleared, the next archive/restore will reconcile it")
            return False, f"{reason}; the package was returned to {src}{note}"
        return False, (f"{reason}; the package could not be returned from {dest} to {src} ({msg}); "
                       "both locations are recorded, retry archive or restore to reconcile")

    with skill_file_lock(catalog_provenance.lock_path()):
        try:
            catalog_provenance.refuse(src, dest)
        except catalog_provenance.CatalogError as exc:
            return False, str(exc)
        if dest.exists() or dest.is_symlink():
            return False, f"destination already exists: {dest}"
        if not _is_skill_package(src, skill_name, origin):
            return False, f"'{skill_name}' at {src} is not a valid skill package; refusing to {action} it"

        def intent(rec: dict[str, Any]) -> None:
            if action == "archive":
                generations = _generations(rec)
                generations[generation] = {"archived_from": origin, "archived_at": archived_at}
                rec.update(archived_from=origin, archived_generation=generation,
                           archive_generations=generations)
            rec["interrupted_relocation"] = receipt

        if not _commit_record(skill_name, intent):
            return False, (f"failed to {action}: could not record the recovery receipt "
                           "in the usage record; nothing was moved")
        ok, msg, interrupted = _move_package(src, dest, action)
        if not ok:
            if interrupted:
                return False, f"{msg}; retry archive or restore '{skill_name}' to reconcile the recorded copies"
            note = "" if _commit_record(skill_name, _abort_apply(receipt)) else (
                "; the recovery receipt could not be cleared, the next archive/restore will reconcile it")
            return False, f"{msg}{note}"
        if action == "archive":
            with suppress(OSError):
                os.utime(dest)  # purge ages archives by mtime; a move keeps the last-edit mtime
        verified = _is_skill_package(dest, skill_name, origin) and not (src.exists() or src.is_symlink())
        if verified and action == "restore":
            verified = _find_skill_dir(skill_name) == dest
        if not verified:
            return compensate(f"failed to {action}: the moved package at {dest} does not resolve "
                              f"as the live skill '{skill_name}'" if action == "restore" else
                              f"failed to {action}: the moved package at {dest} is not a valid "
                              f"archive of '{skill_name}'")
        if not _set_suppression(skill_name, action):
            return compensate(f"failed to {action}: could not update the curator suppression list")
        if not _commit_record(skill_name, _terminal_apply(action, generation, origin, archived_at)):
            return compensate(f"failed to {action}: could not commit the {action} state, "
                              "generation and origin to the usage record")
    _record_relocation_ledger(ledger, ledger_before, action, skill_name, dest, generation, origin)
    _emit_relocation(skill_name, action, receipt["previous_state"])
    return True, f"{action}d to {dest}"


def _settle_recovered(skill_name: str, receipt: dict[str, Any]) -> tuple[bool, str]:
    """Settle a relocation whose move already landed (destination complete, source gone)."""
    action, generation, origin = receipt["action"], receipt["generation"], receipt.get("archived_from")
    src, dest = receipt["source_path"], receipt["destination_path"]
    ledger = _ledger_module()
    before: list[dict[str, str]] = []
    if ledger is not None:
        with suppress(Exception):
            for item in ledger.snapshot_paths(dest):
                try:
                    rel = Path(str(item["path"])).relative_to(dest)
                except (KeyError, ValueError):
                    continue
                before.append({"path": str(src / rel), "sha256": item["sha256"]})
    suppressed_before = skill_name in read_suppressed_names()
    if not _set_suppression(skill_name, action):
        return False, (f"could not update the curator suppression list while settling the "
                       f"interrupted {action} of '{skill_name}'; the recovery receipt is retained")
    if not _commit_record(skill_name, _terminal_apply(action, generation, origin, receipt.get("archived_at"))):
        if _suppression_toggled(skill_name, action):
            _toggle_suppressed_name(skill_name, add=suppressed_before)
        return False, (f"could not commit the interrupted {action} of '{skill_name}' to the usage "
                       "record; the recovery receipt is retained, retry to reconcile")
    _record_relocation_ledger(ledger, before, action, skill_name, dest, generation, origin, recovered=True)
    _emit_relocation(skill_name, action, receipt.get("previous_state"))
    return True, f"{action}d to {dest} (recovered interrupted {action})"


def _reconcile_interrupted(skill_name: str, requested: str) -> Optional[tuple[bool, str]]:
    """Reconcile a recorded interrupted relocation before a fresh archive/restore.

    Returns None when there is nothing to reconcile or the recorded operation has
    been settled/aborted and the requested operation should proceed normally;
    otherwise the result to return to the caller. A partial remainder is only ever
    deleted when it is a subset of the complete copy; differing copies are refused
    with both paths named, never guessed between."""
    receipt, error = _validated_receipt(skill_name)
    if error:
        return False, error
    if receipt is None:
        return None
    action, origin = receipt["action"], receipt.get("archived_from")
    src, dest = receipt["source_path"], receipt["destination_path"]
    for empty, other in ((src, dest), (dest, src)):
        if _is_empty_dir(empty) and _is_skill_package(other, skill_name, origin):
            try:
                _remove_tree(empty)
            except OSError as e:
                return False, f"could not remove the empty directory {empty} while reconciling '{skill_name}': {e}"
    src_exists = src.exists() or src.is_symlink()
    dest_exists = dest.exists() or dest.is_symlink()
    src_valid = src_exists and _is_skill_package(src, skill_name, origin)
    dest_valid = dest_exists and _is_skill_package(dest, skill_name, origin)

    def abort(already: str) -> Optional[tuple[bool, str]]:
        if not _commit_record(skill_name, _abort_apply(receipt)):
            return False, (f"could not clear the interrupted {action} receipt for '{skill_name}'; "
                           "retry archive or restore to reconcile")
        return None if requested == action else (True, already)

    def settle() -> Optional[tuple[bool, str]]:
        ok, msg = _settle_recovered(skill_name, receipt)
        if not ok:
            return False, msg
        return (True, msg) if requested == action else None

    if dest_valid and not src_exists:
        return settle()
    if src_valid and not dest_exists:
        return abort(f"'{skill_name}' is already {'archived' if action == 'restore' else 'live'} at {src}; "
                     f"cleared the interrupted {action} receipt")
    if src_exists and dest_exists:
        try:
            src_manifest, dest_manifest = _package_manifest(src), _package_manifest(dest)
        except OSError as e:
            return False, (f"could not inspect the recorded copies of '{skill_name}' at {src} and {dest}: {e}; "
                           "the recovery receipt is retained")
        if dest_valid and _is_subset(src_manifest, dest_manifest):
            if requested == action:
                try:
                    _remove_tree(src)
                except Exception as e:
                    return False, (f"could not remove the partial source {src} while finishing the "
                                   f"interrupted {action} of '{skill_name}': {e}; both copies kept")
                return settle()
            try:
                _sync_package(dest, src)
                _remove_tree(dest)
            except Exception as e:
                return False, (f"could not restore the partial copy at {src} from the complete copy "
                               f"at {dest}: {e}; both copies kept")
            return abort(f"'{skill_name}' recovered at {src}; cleared the interrupted {action} receipt")
        if src_valid and _is_subset(dest_manifest, src_manifest):
            try:
                _remove_tree(dest)
            except Exception as e:
                return False, (f"could not remove the partial copy at {dest} while reconciling "
                               f"'{skill_name}': {e}; both copies kept")
            return abort(f"'{skill_name}' is already {'archived' if action == 'restore' else 'live'} at {src}; "
                         f"removed the partial copy at {dest} and cleared the interrupted {action} receipt")
        return False, (f"the recorded copies of '{skill_name}' at {src} and {dest} differ; "
                       "refusing to guess which one to keep")
    return False, (f"neither recorded copy of '{skill_name}' at {src} or {dest} is a valid skill package; "
                   "the recovery receipt is retained")


def _relocation_lock():
    """Serialize archive/restore relocations across processes."""
    return skill_file_lock(_skills_dir() / ".locks" / "relocation.lock")


def _valid_skill_name_arg(skill_name: Any) -> bool:
    return (isinstance(skill_name, str) and bool(skill_name) and not skill_name.startswith(".")
            and "/" not in skill_name and "\\" not in skill_name and "\0" not in skill_name)


def _allocate_archive_dest(skill_name: str) -> Path:
    """The archive generation directory for a new archive: the exact name when free
    (an empty rollback directory is reused), else a unique timestamped sibling."""
    root = _archive_dir()
    root.mkdir(parents=True, exist_ok=True)
    exact = root / skill_name
    if not exact.exists() and not exact.is_symlink():
        return exact
    if _is_empty_dir(exact):
        try:
            shutil.rmtree(exact)
            return exact
        except OSError:
            pass
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    suffix = 1
    while True:
        candidate = root / f"{skill_name}-{stamp}" if suffix == 1 else root / f"{skill_name}-{stamp}-{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        if _is_empty_dir(candidate):
            try:
                shutil.rmtree(candidate)
                return candidate
            except OSError:
                pass
        suffix += 1


def archive_skill(skill_name: str) -> tuple[bool, str]:
    """Move a curator-eligible skill dir to ``.archive/`` as a named generation, binding
    its original path to that generation so restore returns exactly this package to its
    category. Never hub; bundled built-ins only with ``curator.prune_builtins``."""
    if not _valid_skill_name_arg(skill_name):
        return False, f"invalid skill name: {skill_name!r}"
    with _relocation_lock():
        return _archive_skill_locked(skill_name)


def _archive_skill_locked(skill_name: str) -> tuple[bool, str]:
    reconciled = _reconcile_interrupted(skill_name, "archive")
    if reconciled is not None:
        return reconciled
    live_dirs = _find_skill_dirs(skill_name)
    skill_dir = live_dirs[0] if live_dirs else None
    if skill_dir is None and _find_external_skill_dir(skill_name) is not None:
        return False, _external_read_only_message(skill_name)
    if not is_curation_eligible(skill_name, skill_dir):
        if is_protected_builtin(skill_name):
            return False, f"skill '{skill_name}' is a protected built-in; it backs load-bearing UX and is never archived or consolidated"
        if is_hub_installed(skill_name):
            return False, f"skill '{skill_name}' is hub-installed; never archive"
        return False, f"skill '{skill_name}' is a bundled built-in; enable curator.prune_builtins to allow pruning it"
    if skill_dir is None:
        return False, f"skill '{skill_name}' not found"
    if is_external_skill_path(skill_dir):
        return False, _external_read_only_message(skill_name)
    if len(live_dirs) > 1:
        return False, (f"multiple live skills named '{skill_name}' exist at "
                       f"{', '.join(str(p) for p in live_dirs)}; refusing to guess which one to archive")
    origin = _relative_to_skills(skill_dir)
    if origin is None or _origin_dest(origin) is None:
        return False, f"skill '{skill_name}' at {skill_dir} is outside the skills tree; refusing to archive it"
    if not _is_skill_package(skill_dir, skill_name, origin):
        return False, f"'{skill_name}' at {skill_dir} is not a valid skill package; refusing to archive it"
    try:
        dest = _allocate_archive_dest(skill_name)
    except OSError as e:
        return False, f"failed to create archive dir: {e}"
    # complete_package: consolidation may have re-homed support files first, so a disk-only capture can come
    # back hollow; the fill from the newest curator backup keeps rollback restorable.
    return _relocate(skill_dir, dest, skill_name, "archive", dest.name, origin,
                     complete_package=True, skill=skill_name)


def _archive_candidates(skill_name: str, record: dict[str, Any]) -> list[Path]:
    """Validated archive generations for *skill_name*, newest layout first: top-level
    generation directories, else the shallowest legacy nested layout. Empty or
    foreign packages are never candidates."""
    root = _archive_dir()
    if not root.exists():
        return []

    def valid(candidate: Path) -> bool:
        generation = candidate.relative_to(root).as_posix()
        origin = _generation_origin(record, generation)
        if origin is None and generation == record.get("archived_generation"):
            origin = record.get("archived_from")
        return _is_skill_package(candidate, skill_name, origin)

    top = sorted(p for p in root.iterdir() if p.is_dir() and valid(p))
    if top:
        return top
    nested = [p for p in root.rglob("*") if p.is_dir() and valid(p)]
    if not nested:
        return []
    shallowest = min(len(p.relative_to(root).parts) for p in nested)
    return sorted(p for p in nested if len(p.relative_to(root).parts) == shallowest)


def restore_skill(skill_name: str) -> tuple[bool, str]:
    """Move the bound archived generation back where it was archived from (its category);
    legacy archives without a generation binding restore to the flat layout. Refuses when
    several valid generations exist with no binding to choose between, when a live skill
    already carries the name, or when the name now collides with a hub/bundled skill."""
    if not _valid_skill_name_arg(skill_name):
        return False, f"invalid skill name: {skill_name!r}"
    with _relocation_lock():
        return _restore_skill_locked(skill_name)


def _restore_skill_locked(skill_name: str) -> tuple[bool, str]:
    reconciled = _reconcile_interrupted(skill_name, "restore")
    if reconciled is not None:
        return reconciled
    if is_hub_installed(skill_name):
        return False, f"skill '{skill_name}' is now hub-installed; restore would shadow the upstream version"
    if is_bundled(skill_name) and not _prune_builtins_enabled():
        return False, f"skill '{skill_name}' is now bundled; restore would shadow the upstream version"
    live_dirs = _find_skill_dirs(skill_name)
    if live_dirs:
        return False, (f"a live skill named '{skill_name}' already exists at {live_dirs[0]}; "
                       "restore would duplicate it")
    archive_root = _archive_dir()
    if not archive_root.exists():
        return False, "no archive directory"
    record = get_record(skill_name)
    candidates = _archive_candidates(skill_name, record)
    if not candidates:
        return False, f"skill '{skill_name}' not found in archive (no valid archived package)"
    by_generation = {p.relative_to(archive_root).as_posix(): p for p in candidates}
    bound = record.get("archived_generation")
    if bound in by_generation:
        chosen = by_generation[bound]
    elif len(candidates) == 1:
        chosen = candidates[0]
    else:
        return False, (f"multiple archived generations of '{skill_name}' exist "
                       f"({', '.join(sorted(by_generation))}) with no recorded binding; "
                       "refusing to guess which one to restore")
    generation = chosen.relative_to(archive_root).as_posix()
    origin = _generation_origin(record, generation)
    if origin is None and (generation == bound or bound is None):
        origin = record.get("archived_from")
    dest = _origin_dest(origin) or _skills_dir() / skill_name
    if _origin_dest(origin) is None:
        origin = None  # legacy/tampered origin: flat layout, and no invalid value in the receipt
    if dest.exists() or dest.is_symlink():
        if _is_empty_dir(dest):
            try:
                shutil.rmtree(dest)
            except OSError as e:
                return False, f"failed to create restore dir: {e}"
        else:
            return False, f"destination already exists: {dest}"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)  # the category may have been removed since archiving
    except OSError as e:
        return False, f"failed to create restore dir: {e}"
    return _relocate(chosen, dest, skill_name, "restore", generation, origin)


def _match_skill_dir(skill_mds: Iterable[Path], skill_name: str) -> Optional[Path]:
    return next((p.parent for p in skill_mds if read_skill_name(p, fallback=p.parent.name) == skill_name), None)


def _find_skill_dirs(skill_name: str) -> list[Path]:
    """Every local skill dir carrying *skill_name* (flat or nested), sorted by path."""
    from agent.skill_utils import iter_skill_index_files
    base = _skills_dir()
    if not base.exists():
        return []
    roots = external_skill_roots()
    return sorted({p.parent for p in iter_skill_index_files(base, "SKILL.md")
                   if not is_external_skill_path(p, roots)
                   and read_skill_name(p, fallback=p.parent.name) == skill_name})


def _find_skill_dir(skill_name: str) -> Optional[Path]:
    """Skill dir by frontmatter ``name`` (flat or nested)."""
    dirs = _find_skill_dirs(skill_name)
    return dirs[0] if dirs else None


def _find_external_skill_dir(skill_name: str) -> Optional[Path]:
    """Skill dir under configured external dirs by frontmatter name."""
    from agent.skill_utils import get_all_skills_dirs
    return next((found for base in get_all_skills_dirs()[1:] if base.exists()
                 if (found := _match_skill_dir((p for p in base.rglob("SKILL.md") if not is_excluded_skill_path(p)),
                                               skill_name)) is not None), None)


# --- Reporting — for the curator CLI / slash command ---
@dataclass(frozen=True)
class _ProvenanceIndex:
    """The four lookups ``provenance()`` needs, resolved once for a whole report.

    Every row asks the same four questions — hub-installed? bundled? in the local store? external-dir
    only? — and each one used to fetch its own answer per call: ``is_hub_installed`` re-parsed
    ``.hub/lock.json`` and re-read every recorded ``install_path`` SKILL.md, ``is_bundled`` re-read
    ``.bundled_manifest``, ``is_external_only`` re-walked the local tree and every external dir. A
    report over N skills was therefore O(N²) in directory walks and file reads — measured 18.5 s for
    189 rows over a 194-skill library. Resolving the four sets once per report makes it O(N).
    ``external`` is read only when a name is not settled by the other three, as the per-name lookup does:
    a report over local skills must not depend on an external mount."""

    hub: frozenset
    bundled: frozenset
    local: frozenset

    @cached_property
    def external(self) -> frozenset:
        return frozenset(_external_skill_names())


def _local_skill_dirs() -> dict[str, Path]:
    """Every local skill's dir by frontmatter name, first match winning — one walk, the map form of ``_find_skill_dir``."""
    base = _skills_dir()
    if not base.exists():
        return {}
    roots = external_skill_roots()
    dirs: dict[str, Path] = {}
    for p in skill_utils.iter_skill_index_files(base, "SKILL.md"):
        if not is_external_skill_path(p, roots):
            dirs.setdefault(read_skill_name(p, fallback=p.parent.name), p.parent)
    return dirs


def _provenance_index() -> _ProvenanceIndex:
    """Every lookup ``provenance()`` needs, resolved in one pass."""
    return _ProvenanceIndex(hub=frozenset(_read_hub_installed_names()),
                            bundled=frozenset(_read_bundled_names()),
                            local=frozenset(_local_skill_dirs()))


def curated_report() -> list[dict[str, Any]]:
    """One backfilled row per curator-managed skill with ``provenance`` and ``_persisted`` (real record exists; fresh
    backfills get their inactivity clock seeded instead of counting as ancient)."""
    data = load_usage()
    index = _provenance_index()
    names = set(list_agent_created_skill_names())
    # Pinned-but-unmanaged skills stay visible or their pin silently vanishes from `curator status`; the local-dir
    # guard keeps stale records for deleted dirs from rendering as ghost rows.
    names.update(name for name, rec in data.items()
                 if rec.get("pinned") and name in index.local and is_curation_eligible(name, index=index))
    return [_report_row(n, data.get(n), _persisted=n in data, provenance=provenance(n, index=index))
            for n in sorted(names)]


def is_external_only(skill_name: str) -> bool:
    """Present under ``skills.external_dirs`` and NOT in the local store (the local copy wins on
    name clashes, mirroring ``is_agent_created``'s external exclusion). An external-only skill is
    externally authored: it was mounted, not learned."""
    return (_find_skill_dir(skill_name) is None and _find_external_skill_dir(skill_name) is not None)


def _external_skill_names() -> set:
    """Frontmatter names of all skills under configured external dirs (one scan per call; the
    router's set-based provenance uses this instead of a per-skill dir lookup)."""
    from agent.skill_utils import get_all_skills_dirs
    names: set = set()
    for base in get_all_skills_dirs()[1:]:
        if not base.exists():
            continue
        for skill_md in base.rglob("SKILL.md"):
            if not is_excluded_skill_path(skill_md):
                names.add(read_skill_name(skill_md, fallback=skill_md.parent.name))
    return names


def provenance(skill_name: str, *, index: Optional[_ProvenanceIndex] = None) -> str:
    """'hub' | 'bundled' | 'external' | 'agent'.

    'external' covers skills mounted from ``skills.external_dirs`` and absent from the local
    store — externally authored, not learned from the user (#108032). 'agent' keeps covering
    agent-authored AND local hand-made skills — the ones the user may edit/delete from the UI
    (external skills stay foreground-editable in place by design, commit 8c8fc6c1ec; the label
    split is about origin, not mutability).

    Pass ``index`` (``_provenance_index()``) when labelling a whole report: without it each call
    re-reads the hub lock, the bundled manifest and both trees."""
    if index is not None:
        return ("hub" if skill_name in index.hub
                else "bundled" if skill_name in index.bundled
                else "external" if (skill_name not in index.local and skill_name in index.external)
                else "agent")
    return ("hub" if is_hub_installed(skill_name)
            else "bundled" if is_bundled(skill_name)
            else "external" if is_external_only(skill_name)
            else "agent")


def usage_report() -> list[dict[str, Any]]:
    """Usage rows for EVERY skill on disk (built-ins and hub included) plus the enabled plugins' skills;
    ``curated_report()`` is the managed subset."""
    data = load_usage()
    index = _provenance_index()
    names = ({name for name, _md in _iter_skill_mds(base, local_only=False)}
             if (base := _skills_dir()).exists() else set())
    rows = [_report_row(n, data.get(n), provenance=provenance(n, index=index), _persisted=n in data)
            for n in names]
    # Plugin skills live in the plugin's own directory and are counted under their qualified name
    # ("meshy:meshy-3d"), so a walk of the skills directory never sees them.
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    discover_plugins()
    rows += [_report_row(n, data.get(n), provenance="plugin", _persisted=n in data)
             for n in (meta["name"] for meta in get_plugin_manager().list_plugin_skill_metadata()) if n not in names]
    return sorted(rows, key=lambda r: r["name"])
