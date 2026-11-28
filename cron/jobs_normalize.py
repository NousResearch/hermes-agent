"""Text and id-list normalizers for ``create_job`` / ``update_job`` fields (moved from cron/jobs.py unchanged)."""
from typing import Any, Optional


def _normalize_job_optional_text(
    value: Any, *, strip_trailing_slash: bool = False
) -> Optional[str]:
    if not isinstance(value, str):
        return None
    return (value.strip().rstrip("/") if strip_trailing_slash else value.strip()) or None


def _normalize_base_url(value: Any) -> Optional[str]:
    return _normalize_job_optional_text(value, strip_trailing_slash=True)


def _normalize_str_list(items: Any) -> Optional[list[str]]:
    """Non-blank stripped items of *items*, or None when nothing remains."""
    return [str(j).strip() for j in items if str(j).strip()] or None


def _normalize_context_from(value: Any) -> Optional[list[str]]:
    """Accept a job id or a list of ids; anything else is None."""
    if isinstance(value, str):
        value = [value]
    return _normalize_str_list(value) if isinstance(value, list) else None


def _normalize_deliver(value: Any) -> Optional[str]:
    """Canonical string form of a ``deliver`` value: ``platform:chat_id[:thread_id]``.

    Every consumer — the scheduler's target resolver and the gateway's ``cron.manage`` wire
    contract (``CronJobRow.deliver: str``) — requires the string. A routing dict
    ``{"platform", "chat_id", "thread_id"}`` (desktop origin pickers, MCP clients, a hand-edited
    jobs.json) used to survive to disk, where ``str(dict)`` silently produced an undeliverable
    Python repr and broke the whole cron listing surface. Coerce here instead of mangling.
    Lists/tuples flatten to a comma-joined string; an unrecognizable value returns None.
    """
    if isinstance(value, dict):
        platform = str(value.get("platform") or "").strip()
        chat_id = str(value.get("chat_id") or "").strip()
        if not platform or not chat_id:
            return None
        thread_id = str(value.get("thread_id") or "").strip()
        return ":".join([platform, chat_id] + ([thread_id] if thread_id else []))
    if isinstance(value, (list, tuple)):
        return ",".join(str(p).strip() for p in value if str(p).strip()) or None
    return _normalize_job_optional_text(value)


def _normalize_failure_deliver(value: Any) -> Optional[str]:
    """failure_deliver shares deliver's value grammar; flatten str/list/dict like the tool layer's
    _normalize_deliver_param for direct create_job callers. Semantic validation happens at
    resolution time via the shared deliver path."""
    if isinstance(value, (list, tuple)):
        return ",".join(str(p).strip() for p in value if str(p).strip()) or None
    return _normalize_deliver(value)
