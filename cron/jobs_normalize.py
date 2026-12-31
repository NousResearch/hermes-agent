"""Text and id-list normalizers for ``create_job`` / ``update_job`` fields (moved from cron/jobs.py unchanged)."""
from collections.abc import Sequence
from typing import Any, Optional

# Internal mark on a job whose ``enabled_toolsets`` nobody named (``cronjob_consent.pin_notify_only``): the list
# is what was approved, and each run also stays within ``platform_toolsets.cron``. Never inferred, never shown.
TOOLSETS_DEFAULTED = "enabled_toolsets_defaulted"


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


def _normalize_enabled_toolsets(value: Any) -> Optional[list[str]]:
    """Per-job toolset allowlist. An explicitly-set EMPTY list means 'nothing allowed' and must
    persist as [] — normalizing it to None would read back as 'no restriction' (#82010). Absent
    or None stays None (the unrestricted default); a non-list raises before anything is stored."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("enabled_toolsets must be a list of toolset names (or [] for none).")
    return [str(j).strip() for j in value if str(j).strip()]


def _normalize_forbidden_final_responses(value: Any) -> list[str] | None:
    if value is None:
        return None
    error = "forbidden_final_responses must be a sequence of non-empty strings (or [] to clear)."
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(error)
    tokens = []
    for item in value:
        if not isinstance(item, str) or not (token := item.strip()):
            raise ValueError(error)
        tokens.append(token)
    return tokens


def drop_default_mark_on_tool_edit(job: dict[str, Any], updated: dict[str, Any]) -> None:
    """A different toolset list is someone's choice, no longer a default bounded by cron's settings. The same
    list is not an edit: the dashboard form resends it with every change."""
    if job.get(TOOLSETS_DEFAULTED) and sorted(updated.get("enabled_toolsets") or []) != sorted(job["enabled_toolsets"] or []):
        updated.pop(TOOLSETS_DEFAULTED)


def _normalize_failure_deliver(value: Any) -> Optional[str]:
    """failure_deliver shares deliver's value grammar; flatten str/list like the tool layer's
    _normalize_deliver_param for direct create_job callers. Semantic validation happens at
    resolution time via the shared deliver path."""
    if isinstance(value, (list, tuple)):
        return ",".join(str(p).strip() for p in value if str(p).strip()) or None
    return _normalize_job_optional_text(value)
