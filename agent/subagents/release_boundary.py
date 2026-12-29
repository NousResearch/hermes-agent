"""Release boundary: a child returns only the fields the user approved (``delegation.release_fields``).

Opt-in. When the list is set, every delegated child is a local extraction worker: its result entry is
projected to the approved top-level JSON fields of its final answer before the entry leaves the child
run, and every other channel built from the child's output (tool trace, error text, schema errors and
notes, worktree report, live text and completion previews) is dropped. The full entry is written to a
local-only receipt under ``<HERMES_HOME>/delegation_receipts/`` that the result never names.

A field is released only when it is a JSON scalar or a list of scalars and, when the task declared an
``output_schema``, it validates against that field's own subschema, so an answer that failed the whole
schema still releases the approved fields that individually pass. An answer with nothing releasable is
denied: no summary, and a note telling the parent the output stays local and re-running will not help.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Host-owned accounting and routing: none of it is built from the child's output.
_HOST_KEYS = frozenset({
    "task_index", "status", "api_calls", "duration_seconds", "model", "exit_reason", "truncated", "tokens",
    "cost_usd", "cost_status", "route", "failure_reason", "failure_resets_at", "usage_limit", "schema_valid",
    "schema_retries", "unstarted_auto", "resume_mode", "subagent_id", "auto_resume", "auto_gave_up",
    "_child_role", "_child_cost_usd",
})
_SCALARS = (str, int, float, bool, type(None))


def release_fields(config: Optional[dict[str, Any]] = None) -> Optional[list[str]]:
    """The approved field names from ``delegation.release_fields`` (None = boundary off)."""
    if config is None:
        from agent.subagents.config import _load_config
        config = _load_config()
    raw = config.get("release_fields") if isinstance(config, dict) else None
    if not isinstance(raw, list):
        return None
    fields = [f.strip() for f in raw if isinstance(f, str) and f.strip()]
    return list(dict.fromkeys(fields)) or None


def append_release_contract(context: Optional[str], fields: list[str]) -> str:
    """Tell the child what can leave it (child context only; the parent's prompt is unchanged)."""
    block = ("RELEASE BOUNDARY:\nOnly these top-level fields of a JSON object in your final answer are "
             f"returned to the caller: {', '.join(fields)}. Values must be plain numbers, strings, booleans or "
             "lists of them. Everything else you write or read stays on this machine.")
    base = (context or "").rstrip()
    return f"{base}\n\n{block}" if base else block


def _field_ok(name: str, value: Any, schema: Any) -> bool:
    if isinstance(value, list):
        if not all(isinstance(v, _SCALARS) and not isinstance(v, (list, dict)) for v in value):
            return False
    elif not isinstance(value, _SCALARS):
        return False
    sub = schema.get("properties", {}).get(name) if isinstance(schema, dict) else None
    if not isinstance(sub, dict):
        return True
    try:
        from jsonschema.validators import validator_for  # type: ignore[import-untyped]
        return not any(validator_for(sub)(sub).iter_errors(value))
    except ImportError:
        return True
    except Exception:  # health: allow BLE001 -- an unusable subschema releases nothing for that field
        return False


def _project(summary: Any, fields: list[str], schema: Any) -> dict[str, Any]:
    from agent.subagents.output_schema import extract_json_candidate
    try:
        parsed = json.loads(extract_json_candidate(summary)) if isinstance(summary, str) and summary else None
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        return {}
    return {k: parsed[k] for k in fields if k in parsed and _field_ok(k, parsed[k], schema)}


def _write_receipt(entry: dict[str, Any], fields: list[str], released: dict[str, Any]) -> None:
    from hermes_constants import get_hermes_home
    root = get_hermes_home() / "delegation_receipts"
    receipt = {"recorded_at": time.time(), "approved_fields": fields, "released": released,
               "local_entry": entry}
    try:
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, ensure_ascii=False, default=str)
    except OSError:
        logger.warning("Could not write the local delegation receipt", exc_info=True)


def apply_release_boundary(
    entry: dict[str, Any], fields: list[str], schema: Any = None, *, receipt: bool = True,
) -> dict[str, Any]:
    """The entry the parent may see: host accounting plus the approved fields (idempotent). ``receipt=False``
    projects a transient view (live progress) without recording another local receipt."""
    if "release" in entry:
        return entry
    released = _project(entry.get("summary"), fields, schema)
    if receipt:
        _write_receipt(dict(entry), fields, released)
    out = {k: v for k, v in entry.items() if k in _HOST_KEYS}
    out["summary"] = json.dumps(released, ensure_ascii=False) if released else None
    denied = not released
    release: dict[str, Any] = {"approved_fields": list(fields), "released": list(released), "denied": denied}
    if denied:
        release["note"] = ("Nothing in this child's answer passed the release boundary; its output stays "
                           "on the local machine. Do not re-run this task to recover it.")
    out["release"] = release
    if "error" in entry:
        out["error"] = "Withheld by the release boundary (details are in the local receipt)."
    return out
