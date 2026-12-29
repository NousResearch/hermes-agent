#!/usr/bin/env python3
"""
Child Agent Isolation — Typed outcome fields for delegated child entries.

Every terminal child result entry built by ``_run_single_child`` (and the
fabricated entries produced by the batch aggregator) is stamped through
``apply_child_outcome`` so callers can rely on a consistent ``success``
boolean and, for failures, an ``error_type`` from ``ChildErrorType``.
"""

import enum
from typing import Any, Dict, Optional


class ChildErrorType(str, enum.Enum):
    TIMEOUT = "timeout"
    CRASH = "crash"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"


# Terminal entry status -> typed error category.  ``error`` is an unhandled
# child-run exception (the old ``crash`` category); ``failed`` is a structured
# child failure reported by the conversation loop.
_STATUS_TO_ERROR_TYPE = {
    "timeout": ChildErrorType.TIMEOUT.value,
    "error": ChildErrorType.CRASH.value,
    "failed": ChildErrorType.FAILED.value,
    "interrupted": ChildErrorType.INTERRUPTED.value,
    "cancelled": ChildErrorType.CANCELLED.value,
    "blocked": ChildErrorType.BLOCKED.value,
}


def apply_child_outcome(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Stamp ``success`` (and failure ``error_type``) on a terminal child entry.

    Success entries carry ``success=True`` and no ``error_type``.  Every failure
    status produced by the delegation runtime maps to a ``ChildErrorType``;
    unknown statuses are reported as failures without inventing a category.
    Idempotent, so callers can safely stamp at construction and again after
    later status rewrites (effect fence, resumable classification).
    """
    status = str(entry.get("status") or "")
    if status == "completed":
        entry["success"] = True
        entry.pop("error_type", None)
        return entry
    entry["success"] = False
    error_type: Optional[str] = _STATUS_TO_ERROR_TYPE.get(status)
    if error_type is not None:
        entry["error_type"] = error_type
    else:
        entry.pop("error_type", None)
    return entry
