"""A stopped child's stop receipt: each tool call's outcome, classified when its result row is built
(``CallOutcomeLedger``, the child's ``_call_outcome_recorder``), and the receipt the parent sees
(``stop_receipt``). Kept apart from ``child_run`` (worker lifecycle), which only attaches the ledger and
asks for the receipt."""

from __future__ import annotations

import json
import threading
from typing import Any, Optional

from agent.subagents.results import _looks_like_error_output, _stringify_tool_content, _summarize_tool_arguments
from tools.connectors import is_connector_name
from tools.deferral import normalize_tool_call_entries
from tools.tool_search_catalog import TOOL_CALL_NAME

_STOP_RECEIPT_CALLS_CAP = 20


def _reports_failure(content: str) -> bool:
    """The tool's own failure signal: an error marker (``_looks_like_error_output``), or a structured result
    whose ``success`` is false or whose ``exit_code`` is non-zero (terminal, execute_code, file tools)."""
    if _looks_like_error_output(content):
        return True
    try:
        parsed = json.loads(content) if content.lstrip().startswith("{") else None
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        return False
    exit_code = parsed.get("exit_code")
    return parsed.get("success") is False or (
        isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0)


def _bridge_split(arguments: Any) -> Optional[tuple[list[dict[str, Any]], bool]]:
    """The calls a deferred-tool bridge call (``tool_call``) names, read by the dispatcher's own normalizer
    (``normalize_tool_call_entries``: batch or legacy single shape, ``calls``/``arguments`` as JSON strings),
    plus whether it took the connector-batch branch (every entry a connector: one indexed reply). None when the
    arguments do not normalize; the dispatcher refused those as one failed ``tool_call``."""
    try:
        args = json.loads(arguments, strict=False) if isinstance(arguments, str) else arguments
    except ValueError:
        return None
    entries, error = normalize_tool_call_entries(args if isinstance(args, dict) else {})
    if error or not entries:
        return None
    return entries, all(is_connector_name(e["name"]) for e in entries)


def _bridge_results(content: Any) -> Optional[dict[int, dict[str, Any]]]:
    """A connector batch reply's per-call results keyed by ``index`` (``assemble_results`` shape), or None when
    it is not that shape (then every entry shares the call's own outcome)."""
    try:
        parsed = json.loads(_stringify_tool_content(content)) if not isinstance(content, dict) else content
    except ValueError:
        return None
    results = parsed.get("results") if isinstance(parsed, dict) else None
    if not isinstance(results, list):
        return None
    indexed = {r["index"]: r for r in results if isinstance(r, dict) and isinstance(r.get("index"), int)}
    return indexed or None


def _bridge_entry_outcome(entry: Optional[dict[str, Any]]) -> str:
    """One bridged call's outcome: ``INTERRUPTED`` is an explicit not-started (the stop landed before it was
    made); a slot the gateway filled for a missing reply (``PROVIDER_ERROR``) has no acknowledgement, so it is
    unknown, never skipped; any other error is the tool's own failure."""
    error = entry.get("error") if entry else None
    if entry is None or (isinstance(error, dict) and error.get("code") == "PROVIDER_ERROR"):
        return "unknown"
    if isinstance(error, dict):
        return "skipped" if error.get("code") == "INTERRUPTED" else "failed"
    if error is not None:
        return "failed"
    response = entry.get("response")
    return "failed" if isinstance(response, dict) and _reports_failure(json.dumps(response)) else "succeeded"


def _receipt_entries(name: str, arguments: Any, call_id: str, outcome: str,
                     content: Any = None) -> list[tuple[str, Any, str, str]]:
    """``(tool, arguments, outcome, evidence id)`` per operation one call performed. A bridge call is named by
    the tool(s) it ran: a local call (the loop splits local batches into one call each) keeps its own id and
    reply; a connector batch splits into its indexed calls, each with the ``<id>#<index>`` id it ran under and
    its own result when the reply carries one."""
    split = _bridge_split(arguments) if name == TOOL_CALL_NAME else None
    if split is None:
        return [(name or "unknown", arguments, outcome, call_id)]
    entries, connector_batch = split
    results = _bridge_results(content) if connector_batch and outcome in ("succeeded", "failed") else None
    return [(e["name"], e["arguments"],
             _bridge_entry_outcome(results.get(i)) if results is not None else outcome,
             f"{call_id}#{i}" if connector_batch and call_id else call_id)
            for i, e in enumerate(entries)]


def _recorded_outcome(content: Any, *, failed: bool, effect_disposition: Optional[str]) -> str:
    """One call's outcome from its raw result. ``succeeded`` means the tool returned without reporting a failure
    (its own report, not an independent check of its effect); ``failed`` reported one; ``skipped`` never
    started (``effect_disposition: none``); ``unknown`` was cut off mid-run."""
    if effect_disposition == "none":
        return "skipped"
    if effect_disposition is not None:
        return "unknown"
    return "failed" if failed or _reports_failure(_stringify_tool_content(content)) else "succeeded"


class CallOutcomeLedger:
    """A delegated child's ``_call_outcome_recorder``: each call's receipt lines, classified when its result row
    is built (``record_call_outcome``), so neither untrusted-data wrapping nor a mid-run compression that rewrites
    or drops rows can alter or omit what the stop receipt reports. Ordered by result time; one line set per id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, list[tuple[str, Any, str, str]]] = {}

    def __call__(self, call_id: Any, name: str, arguments: Any, result: Any, *, failed: bool,
                 effect_disposition: Optional[str] = None) -> None:
        cid = str(call_id or "")
        lines = _receipt_entries(name, arguments, cid, _recorded_outcome(
            result, failed=failed, effect_disposition=effect_disposition), result)
        with self._lock:
            self._entries[cid or f"_anon{len(self._entries)}"] = lines

    def snapshot(self) -> dict[str, list[tuple[str, Any, str, str]]]:
        with self._lock:
            return dict(self._entries)


def _message_entries(call: dict[str, Any], row: Optional[dict[str, Any]]) -> list[tuple[str, Any, str, str]]:
    """Receipt lines for a call the ledger never saw (no result row was built for it: cut off mid-run, or a
    recovery path wrote its row), read from the transcript row if any."""
    fn = call.get("function") or {}
    if row is None:
        outcome = "unknown"
    else:
        outcome = _recorded_outcome(row.get("content", ""), failed=False,
                                    effect_disposition=row.get("effect_disposition"))
    return _receipt_entries(str(fn.get("name") or "unknown"), fn.get("arguments", ""), str(call.get("id") or ""),
                            outcome, row.get("content") if row else None)


def stop_receipt(messages: list[dict[str, Any]], ledger: Optional[CallOutcomeLedger] = None) -> dict[str, Any]:
    """What a stopped child's tool calls did, from outcomes recorded as each result was built (never a rerun,
    never a rollback), plus any call in the transcript the ledger never saw: counts per outcome and each call
    (tool, outcome, call id, sanitized target such as a path) so every count points at the calls behind it. The
    calls list keeps the latest ``_STOP_RECEIPT_CALLS_CAP``; ``omitted`` counts the older calls left out."""
    recorded = ledger.snapshot() if ledger is not None else {}
    rows = {m.get("tool_call_id"): m for m in messages if m.get("role") == "tool"}
    lines = [line for entries in recorded.values() for line in entries]
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            if isinstance(call, dict) and str(call.get("id") or "") not in recorded:
                lines += _message_entries(call, rows.get(call.get("id")))
    receipt: dict[str, Any] = {"succeeded": 0, "failed": 0, "skipped": 0, "unknown": 0, "calls": []}
    for tool, arguments, outcome, evidence in lines:
        receipt[outcome] += 1
        targets = _summarize_tool_arguments(arguments if isinstance(arguments, str) else json.dumps(arguments))["targets"]
        target = next((str(v)[:120] for v in targets.values() if isinstance(v, str) and v), None)
        receipt["calls"].append({"tool": tool, "outcome": outcome, "call_id": evidence,
                                 **({"target": target} if target else {})})
    if len(receipt["calls"]) > _STOP_RECEIPT_CALLS_CAP:
        receipt["omitted"] = len(receipt["calls"]) - _STOP_RECEIPT_CALLS_CAP
        receipt["calls"] = receipt["calls"][-_STOP_RECEIPT_CALLS_CAP:]
    return receipt
