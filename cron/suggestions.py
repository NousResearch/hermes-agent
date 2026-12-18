"""Suggestions: proposed automations and one-off next steps the user accepts with one tap.

Two kinds share one store (``kind`` on each record; records written before kinds existed are jobs):

- ``job``: a ready-to-run cron job spec. Accepting calls ``cron.jobs.create_job`` with the stored
  ``job_spec`` (no second job engine).
- ``step``: a one-off next step, stored as an editable ``draft`` the user sends themselves. Opening it
  marks it accepted and hands back the draft text; it never reaches ``create_job`` and nothing runs
  until the user sends the (edited) draft as an ordinary message. ``goal`` optionally names the goal
  the step came from (``{"title", "session_id"}``) so a surface can open the draft in that chat.

Either kind is dismissed (latched by ``dedup_key`` so it is never re-offered). Every proposal flows
through here regardless of source: ``catalog`` (curated starters), ``blueprint`` (skill ``blueprint:``
blocks, see ``cron/skill_blueprints.py``), ``usage`` (self-improvement review), ``integration``
(connected account). Nothing auto-creates (consent-first). Storage mirrors ``cron/jobs.py`` (atomic
replace, 0600).

Every decision is a claim under one cross-process lock (``.suggestions.json.lock`` beside the store), so
two processes (gateway, CLI, dashboard workers) racing on one record see exactly one winner: one
opened draft, one durable job. Only ``pending`` records move; a dismiss never touches an accepted one.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now
from utils import atomic_json_write

logger = logging.getLogger(__name__)

# Per-profile by design (anchored on get_hermes_home(), see cron/jobs.py). Optional test override;
# production resolves the path at CALL time so multiplexed profile ticks (set_hermes_home_override)
# cannot leak one profile's suggestions into the import-time home.
# Per-profile by design (issue #4707): suggestions live alongside the active profile's cron store. Anchor on
# get_hermes_home() (profile home), not the shared default root. Same pattern as cron/executions.py.
SUGGESTIONS_FILE: Optional[Path] = None

# In-process half of the store lock; ``_store_lock`` adds the cross-process flock. Every
# load->modify->save cycle holds both (gateway, CLI and dashboard workers all write this file).
_suggestions_lock = threading.Lock()

# Bounded wait for the cross-process lock. A dead holder releases it with its process, so only a live
# wedged writer can hit this; the decision then fails closed instead of racing that writer.
_STORE_LOCK_TIMEOUT_SECONDS = 30.0


class SuggestionStoreBusy(TimeoutError):
    """Another process held the suggestions lock past the timeout; nothing was changed."""


class SuggestionChanged(ValueError):
    """The job a person reviewed is not what accepting would schedule now; nothing was changed."""


class SuggestionClaimAmbiguous(RuntimeError):
    """A dead accept from before claim ids may already have created a job that cannot be told apart
    from another; nothing was changed. Check the cron jobs, then dismiss."""

# Cap pending suggestions so the list never becomes a nag wall; when full, new ones are dropped.
MAX_PENDING = 5

VALID_SOURCES = frozenset({"catalog", "blueprint", "usage", "integration"})
KIND_JOB = "job"
KIND_STEP = "step"
_STATUS_PENDING = "pending"
_STATUS_ACCEPTED = "accepted"
_STATUS_DISMISSED = "dismissed"


def _current_suggestions_file() -> Path:
    return SUGGESTIONS_FILE or (get_hermes_home().resolve() / "cron" / "suggestions.json")


def _ensure_dir() -> None:
    from cron.jobs import _ensure_cron_dir

    _ensure_cron_dir(_current_suggestions_file().parent)


@contextlib.contextmanager
def _store_lock():
    """Hold the store for one load->modify->save cycle, across threads AND processes. Without a
    flock backend it degrades to in-process locking; a timeout raises ``SuggestionStoreBusy``."""
    from cron.jobs import _acquire_flock, _release_flock

    with _suggestions_lock:
        _ensure_dir()
        path = _current_suggestions_file()
        lock_fd = open(path.with_name(f".{path.name}.lock"), "a+", encoding="utf-8-sig")
        try:
            acquired = _acquire_flock(lock_fd, _STORE_LOCK_TIMEOUT_SECONDS)
        except OSError as exc:  # Windows LK_LOCK gives up with OSError after its own retries
            lock_fd.close()
            raise SuggestionStoreBusy(f"suggestions store is locked by another process ({exc})") from exc
        if acquired is False:
            lock_fd.close()
            raise SuggestionStoreBusy("suggestions store is locked by another process")
        try:
            yield
        finally:
            _release_flock(lock_fd)


def _load_raw() -> dict[str, Any]:
    suggestions_file = _current_suggestions_file()
    if not suggestions_file.exists():
        return {"suggestions": []}
    try:
        with open(suggestions_file, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("suggestions.json unreadable (%s); starting empty", e)
        return {"suggestions": []}
    if isinstance(data, dict) and isinstance(data.get("suggestions"), list):
        return data
    if isinstance(data, list):
        return {"suggestions": data}
    logger.warning("suggestions.json malformed; starting empty")
    return {"suggestions": []}


def _save_raw(suggestions: list[dict[str, Any]]) -> None:
    _ensure_dir()
    payload = {"suggestions": suggestions, "updated_at": _hermes_now().isoformat()}
    atomic_json_write(_current_suggestions_file(), payload, mode=0o600)


def _settle_dead_claims(suggestions: list[dict[str, Any]]) -> bool:
    """Settle every pending record whose claim carries an id; call under ``_store_lock`` (so each
    claim's holder is gone) and save when True is returned. The job stamped with the claim's id is
    adopted (the record becomes accepted, linked to that job, wherever it delivers); a claim whose
    job never landed is released. Legacy claims (no id) are left for :func:`_legacy_claim_blocks`."""
    from cron.jobs import load_jobs

    claimed = [s for s in _pending(suggestions) if s.get("accepting_claim")]
    if not claimed:
        return False
    by_claim = {j.get("suggestion_claim"): j for j in load_jobs() if j.get("suggestion_claim")}
    for record in claimed:
        job = by_claim.get(record["accepting_claim"])
        if job is not None:
            _resolve_record(record, _STATUS_ACCEPTED, job_id=job.get("id"))
        else:
            record.pop("accepting_at", None)
            record.pop("accepting_claim", None)
    return True


def load_suggestions() -> list[dict[str, Any]]:
    """Return all suggestion records (any status). A record left claimed by an accept that died is
    settled first, so no reader previews, lists or offers to dismiss a job that already exists.
    Reads without such a claim take no lock; a live holder past the timeout yields the raw store."""
    suggestions = _load_raw().get("suggestions", [])
    if not any(s.get("accepting_claim") for s in _pending(suggestions)):
        return suggestions
    try:
        with _store_lock():
            suggestions = _load_raw().get("suggestions", [])
            if _settle_dead_claims(suggestions):
                _save_raw(suggestions)
    except SuggestionStoreBusy:
        logger.debug("suggestions store busy; listing without settling interrupted accepts")
    return suggestions


def suggestion_kind(record: dict[str, Any]) -> str:
    """``job`` or ``step``; records saved before kinds existed are jobs."""
    return KIND_STEP if record.get("kind") == KIND_STEP else KIND_JOB


def _pending(suggestions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in suggestions if s.get("status") == _STATUS_PENDING]


def list_pending() -> list[dict[str, Any]]:
    """Return pending suggestions in creation order (oldest first)."""
    return _pending(load_suggestions())


_PROACTIVE_OFF = frozenset({"off", "false", "0", "no"})
_PROACTIVE_ON = frozenset({"on", "true", "1", "yes"})


def suggestion_policy() -> str:
    """The current profile's ``cron.proactive`` as ``on`` / ``off`` / ``unavailable``.

    Unset means on (the default). A value that is neither on nor off (or a ``cron`` key that is not a
    mapping) is ``unavailable``: nothing proactive is offered until it resolves."""
    from hermes_cli.config import load_config_readonly

    cron_cfg = load_config_readonly().get("cron")
    if cron_cfg is None:
        return "on"
    if not isinstance(cron_cfg, dict):
        return "unavailable"
    value = cron_cfg.get("proactive")
    value = "on" if value is None else str(value).strip().lower()
    return "off" if value in _PROACTIVE_OFF else "on" if value in _PROACTIVE_ON else "unavailable"


def pending_snapshot() -> dict[str, Any]:
    """Pending suggestions plus the store's ``revision`` (its last write time), read in one load so
    a client can tell a stale list from a newer one."""
    load_suggestions()  # settle interrupted accepts first; the revision then reflects that write
    data = _load_raw()
    return {
        "revision": str(data.get("updated_at") or ""),
        "suggestions": _pending(data.get("suggestions", [])),
    }


def _validated(title: str, source: str, dedup_key: str) -> None:
    if source not in VALID_SOURCES:
        raise ValueError(f"unknown suggestion source: {source!r}")
    if not title.strip() or not dedup_key.strip():
        raise ValueError("title and dedup_key are required")


def _add_record(fields: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Append one pending record unless its ``dedup_key`` was already offered or the backlog is full."""
    dedup_key = fields["dedup_key"]
    with _store_lock():
        suggestions = _load_raw().get("suggestions", [])
        if any(
            existing.get("dedup_key") == dedup_key
            and existing.get("status") in (_STATUS_DISMISSED, _STATUS_ACCEPTED, _STATUS_PENDING)
            for existing in suggestions
        ):
            return None
        if len(_pending(suggestions)) >= MAX_PENDING:
            logger.info("Suggestion backlog full (%d); dropping %r", MAX_PENDING, fields["title"])
            return None

        record = {
            "id": uuid.uuid4().hex[:12],
            **fields,
            "status": _STATUS_PENDING,
            "created_at": _hermes_now().isoformat(),
        }
        suggestions.append(record)
        _save_raw(suggestions)
        return record


def add_suggestion(
    *, title: str, description: str, source: str, job_spec: dict[str, Any], dedup_key: str,
) -> Optional[dict[str, Any]]:
    """Register a pending job suggestion. Returns the record, or None when skipped: the same
    ``dedup_key`` was already decided on or is still pending (never re-offer, never duplicate), or
    the pending list is full (``MAX_PENDING``). ``job_spec`` is passed straight to
    ``cron.jobs.create_job`` on accept."""
    _validated(title, source, dedup_key)
    return _add_record({
        "kind": KIND_JOB,
        "title": title.strip(),
        "description": description.strip(),
        "source": source,
        "job_spec": job_spec,
        "dedup_key": dedup_key.strip(),
    })


def add_step_suggestion(
    *, title: str, description: str, source: str, draft: str, dedup_key: str,
    goal: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Register a pending one-off next step. ``draft`` is the message the user edits and sends;
    ``goal`` (``{"title", "session_id"}``, both optional) ties it to the goal it serves. Skips
    exactly like :func:`add_suggestion`."""
    _validated(title, source, dedup_key)
    if not draft.strip():
        raise ValueError("a step suggestion needs a draft")
    record: dict[str, Any] = {
        "kind": KIND_STEP,
        "title": title.strip(),
        "description": description.strip(),
        "source": source,
        "draft": draft.strip(),
        "dedup_key": dedup_key.strip(),
    }
    tie = {k: str(v).strip() for k, v in (goal or {}).items() if k in ("title", "session_id") and str(v or "").strip()}
    if tie:
        record["goal"] = tie
    return _add_record(record)


def _resolve(suggestions: list[dict[str, Any]], ref: str) -> Optional[dict[str, Any]]:
    for s in suggestions:
        if s.get("id") == ref:
            return s
    if ref.isdigit():
        pending = _pending(suggestions)
        idx = int(ref) - 1
        if 0 <= idx < len(pending):
            return pending[idx]
    for s in suggestions:
        if s.get("title", "").lower() == ref.lower():
            return s
    return None


def get_suggestion(ref: str) -> Optional[dict[str, Any]]:
    """Resolve a suggestion by id, 1-based pending index, or exact (case-insensitive) title."""
    return _resolve(load_suggestions(), ref)


def _resolve_record(record: dict[str, Any], status: str, **fields: Any) -> None:
    """Move a claimed record to its final ``status``; call under ``_store_lock`` and save after."""
    record.pop("accepting_at", None)
    record.pop("accepting_claim", None)
    record.update(fields, status=status, resolved_at=_hermes_now().isoformat())


def dismiss_suggestion(ref: str) -> bool:
    """Dismiss a PENDING suggestion (latched — never re-offered for its dedup_key). An accepted one
    (its job or draft is already out) is left untouched and False is returned, including one whose
    interrupted accept already created its job (settled to accepted here, not dismissed)."""
    with _store_lock():
        suggestions = _load_raw().get("suggestions", [])
        settled = _settle_dead_claims(suggestions)
        s = _resolve(suggestions, ref)
        if not s or s.get("status") != _STATUS_PENDING:
            if settled:  # an interrupted accept's job exists: record it, never claim a dismiss
                _save_raw(suggestions)
            return False
        _resolve_record(s, _STATUS_DISMISSED)
        _save_raw(suggestions)
        return True


def open_step_draft(ref: str) -> Optional[dict[str, Any]]:
    """Open a step suggestion's draft: the pending -> accepted move happens once, under the lock.

    Returns ``{"suggestion": record, "draft": text, "opened": bool}``: ``opened`` is True only for the
    call that accepted it, so a repeated open (a double click, a second surface) learns a draft is
    already out and must not open another. None when ``ref`` is unknown, a job, or dismissed. Nothing
    is scheduled or run here."""
    with _store_lock():
        suggestions = _load_raw().get("suggestions", [])
        s = _resolve(suggestions, ref)
        if not s or suggestion_kind(s) != KIND_STEP or s.get("status") == _STATUS_DISMISSED:
            return None
        opened = s.get("status") == _STATUS_PENDING
        if opened:
            _resolve_record(s, _STATUS_ACCEPTED)
            _save_raw(suggestions)
        return {"suggestion": dict(s), "draft": str(s.get("draft") or ""), "opened": opened}


def _legacy_claim_blocks(record: dict[str, Any]) -> None:
    """A pending record still carrying ``accepting_at`` but no ``accepting_claim`` was claimed by an
    accept from before claim ids that died before recording its outcome. Its job (if any) carries no
    identity and may since have been edited (prompt, name, delivery), so any unstamped job that is not
    provably older than the claim could be it: raise :class:`SuggestionClaimAmbiguous` rather than
    adopt a stranger or create a duplicate. Unreadable or mixed (naive vs aware) timestamps count as
    "could be it"."""
    from cron.jobs import load_jobs

    try:
        claimed: Optional[datetime] = datetime.fromisoformat(str(record["accepting_at"]))
    except (KeyError, TypeError, ValueError):
        claimed = None
    for job in load_jobs():
        if job.get("suggestion_claim"):
            continue
        try:
            older = claimed is not None and datetime.fromisoformat(str(job.get("created_at"))) < claimed
        except (TypeError, ValueError):  # unparseable, or naive vs aware: cannot be ordered
            older = False
        if not older:
            raise SuggestionClaimAmbiguous(
                f"suggestion {record.get('id')}: an interrupted accept may already have created job "
                f"{job.get('id')}; check `hermes cron list` before dismissing the suggestion")


def _effective_spec(record: dict[str, Any], origin: Optional[dict[str, Any]]) -> dict[str, Any]:
    """The exact kwargs accept hands to create_job: the stored spec, plus ``origin`` unless it has one."""
    spec = dict(record.get("job_spec") or {})
    if origin is not None and "origin" not in spec:
        spec["origin"] = origin
    return spec


def _review_delivery_targets(job: dict) -> list[dict]:
    """Where a running gateway's delivery of ``job`` posts, for a review shown before it exists:
    ``_resolve_delivery_targets`` plus the per-target surface choice ``_prepare_target_delivery``
    makes (``in_channel`` posts to the channel itself, not the origin thread) and the workspace
    (``scope_id``) an origin target is sent under. Reads the current profile's config."""
    from cron import scheduler_delivery as delivery
    from gateway.config import Platform, load_gateway_config
    from gateway.relay import relay_fronted_platforms

    origin = delivery._resolve_origin(job) or {}
    mirror_enabled = delivery._cron_mirror_delivery_enabled(job)
    config = None
    reviewed = []
    for target in delivery._resolve_delivery_targets(job, skipped=[]):
        platform_name = str(target.get("platform") or "")
        origin_target, _, _, _, continuable = delivery._continuable_gate(
            job, target, origin, mirror_enabled=mirror_enabled)
        thread_id = target.get("thread_id")
        if continuable:
            config = config or load_gateway_config()
            platform = Platform(platform_name.lower())
            pconfig = config.platforms.get(platform)
            if (pconfig is None or not pconfig.enabled) and platform_name.lower() in relay_fronted_platforms():
                pconfig = config.platforms.get(Platform.RELAY)
            if delivery._resolve_cron_surface_mode(pconfig, platform_name) == "in_channel":
                thread_id = None
        entry = {"platform": platform_name, "chat_id": str(target.get("chat_id") or ""), "thread_id": thread_id}
        if origin_target and origin.get("scope_id"):
            entry["scope_id"] = str(origin["scope_id"])
        reviewed.append(entry)
    return reviewed


def job_review(record: dict[str, Any], *, origin: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """What accepting a job suggestion schedules, for a review shown before it exists: the deliver
    value create_job stores, the chats that value resolves to right now (None when it cannot be
    resolved here, [] when results stay local), and ``spec_digest`` over the exact spec AND those
    resolved chats, so a changed home channel invalidates a review just like a changed prompt.
    Resolution reads the CURRENT profile's delivery config: call it inside the owning profile's scope."""
    from cron.job_args import _normalize_deliver_param

    spec = _effective_spec(record, origin)
    deliver = _normalize_deliver_param(spec.get("deliver")) or ("origin" if spec.get("origin") else "local")
    targets: Optional[list[dict[str, Any]]] = None
    try:
        targets = _review_delivery_targets({**spec, "deliver": deliver})
    except Exception:  # health: allow BLE001 -- the review shows the raw deliver value instead
        logger.debug("could not resolve suggestion delivery for %s", record.get("id"), exc_info=True)
    # The accepting chat counts by where it routes (a renamed chat is the same destination; the same
    # Slack channel id in another workspace is not).
    origin_now = spec.get("origin")
    route = ({k: origin_now.get(k) for k in ("platform", "chat_id", "thread_id", "scope_id")}
             if isinstance(origin_now, dict) else origin_now)
    blob = json.dumps({"job_spec": record.get("job_spec") or {}, "origin": route, "deliver": deliver,
                       "targets": targets},
                      sort_keys=True, separators=(",", ":"), default=str)
    return {"spec_digest": hashlib.sha256(blob.encode("utf-8")).hexdigest(), "deliver": deliver,
            "targets": targets}


def accept_suggestion(
    ref: str, *, origin: Optional[dict[str, Any]] = None,
    guard: Optional[Callable[[dict[str, Any]], None]] = None,
) -> Optional[dict[str, Any]]:
    """Accept a job suggestion: create the real cron job from its ``job_spec``. Returns the job dict,
    or None if not found / not pending / a step (steps open a draft via :func:`open_step_draft` and
    never become jobs). ``origin`` (platform/chat) is merged so "origin" delivery routes back to the
    chat where the user accepted.

    The claim, the job creation and the outcome all happen under the cross-process store lock, so
    concurrent accepts (REST, CLI, gateway; any process) create exactly one durable job and a dismiss
    waits for the outcome. ``accepting_at`` is persisted before creating so a holder that dies
    mid-accept is reconciled against jobs.json instead of duplicated: the claim's id
    (``accepting_claim``) is stored on the job it creates, so only that job is ever adopted. Adoption
    happens before the guard and returns None like any non-pending record: the adopted job delivers
    where its original accept sent it, which a review from another chat never described.

    ``guard`` is called with the locked record (a copy) before anything is claimed; it raises (for
    example :class:`SuggestionChanged` when the record no longer matches what was reviewed) to refuse,
    and nothing is written. Checking here, not before the call, means no other process can change the
    record between the check and the job it creates."""
    from cron.scheduler import (
        CronSchedulerRegistrationError, create_job_with_scheduler_registration,
    )

    with _store_lock():
        suggestions = _load_raw().get("suggestions", [])
        if _settle_dead_claims(suggestions):
            _save_raw(suggestions)
        s = _resolve(suggestions, ref)
        if not s or s.get("status") != _STATUS_PENDING or suggestion_kind(s) != KIND_JOB:
            return None
        if s.get("accepting_at"):
            _legacy_claim_blocks(s)
        if guard is not None:
            guard(json.loads(json.dumps(s, default=str)))
        spec = _effective_spec(s, origin)

        claim_id = uuid.uuid4().hex
        s["accepting_at"] = _hermes_now().isoformat()
        s["accepting_claim"] = claim_id
        _save_raw(suggestions)

        try:
            job = create_job_with_scheduler_registration(**spec, _suggestion_claim=claim_id)
        except CronSchedulerRegistrationError as exc:
            # The job is already durable: resolve the suggestion so a retry cannot create a second copy.
            _resolve_record(s, _STATUS_ACCEPTED, job_id=exc.job.get("id"))
            _save_raw(suggestions)
            raise
        except Exception:
            # Nothing was persisted (create_job validates before writing): release the claim.
            s.pop("accepting_at", None)
            s.pop("accepting_claim", None)
            _save_raw(suggestions)
            raise
        _resolve_record(s, _STATUS_ACCEPTED, job_id=job.get("id"))
        _save_raw(suggestions)
        return job


def clear_resolved() -> int:
    """Drop ACCEPTED job records from disk (they served their purpose once the job exists); dismissed
    records and accepted steps (no job carries their latch) are RETAINED for their dedup_key.
    Returns the count removed."""
    with _store_lock():
        suggestions = _load_raw().get("suggestions", [])
        kept = [
            s for s in suggestions
            if s.get("status") != _STATUS_ACCEPTED or suggestion_kind(s) == KIND_STEP
        ]
        removed = len(suggestions) - len(kept)
        if removed:
            _save_raw(kept)
        return removed
