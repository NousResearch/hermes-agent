"""This call's approval decision, kept until the executor stamps it on the tool result row.

The per-call gate (``tools.approval_gate``) records every decision here; the executor pops it into the
tool message's ``display_metadata`` (durable, never sent to the model). Keys carry the profile and
session (:func:`approval.context.approval_owner`), so two sessions that reuse a tool call id never read
each other's record. Kept apart from the gate so the executor can read records without importing the
gate's tool and config dependencies.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

from approval.context import approval_owner

logger = logging.getLogger(__name__)

_records: dict[tuple[str, str, str, str], dict] = {}
_records_lock = threading.Lock()
_RECORDS_MAX = 256


def record_decision(tool_name: str, tool_call_id: str, record: dict) -> None:
    """Log the decision and keep it for this call (a call without an id is logged only)."""
    logger.info("tool approval: %s %s (%s)", tool_name, record["decision"], record)
    if not tool_call_id:
        return
    with _records_lock:
        _records[(*approval_owner(), tool_call_id, tool_name)] = record
        while len(_records) > _RECORDS_MAX:
            _records.pop(next(iter(_records)))


def pop_record(tool_name: str, tool_call_id: Optional[str]) -> Optional[dict]:
    """This call's approval record, once."""
    with _records_lock:
        return _records.pop((*approval_owner(), tool_call_id or "", tool_name), None)
