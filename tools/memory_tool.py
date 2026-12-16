#!/usr/bin/env python3
"""Memory Tool - persistent curated memory (MEMORY.md = agent notes, USER.md = user
profile). Both enter the system prompt as a FROZEN snapshot at session start;
mid-session writes hit disk but never change the prompt (prefix cache intact).
Single `memory` tool: add/patch/remove or a batch `operations` list."""

import copy
import json
import logging
from contextvars import ContextVar
from pathlib import Path
from hermes_constants import get_hermes_home
from typing import Dict, Any, List, Optional, Tuple

from utils import is_truthy_value
from tools.registry import no_cache_check_fn

# fcntl is Unix-only; Windows uses msvcrt. MemoryStore reads both lazily from
# this module (tests patch ``memory_tool.fcntl``).
msvcrt = None
try:
    import fcntl
except ImportError:
    fcntl = None
    try:
        import msvcrt
    except ImportError:
        pass

logger = logging.getLogger(__name__)

# One tool-definition pass must use ONE config decision for availability and the
# dynamic target schema: the check_fn result flows to the immediately following
# dynamic_schema_overrides call; ContextVar isolates concurrent profile builds.
_memory_surface_flags: ContextVar[Optional[tuple[bool, bool]]] = ContextVar("memory_surface_flags", default=None)


def get_memory_dir() -> Path:
    """Profile-scoped memories dir, resolved per call (HERMES_HOME may switch after import)."""
    return get_hermes_home() / "memories"


from tools.memory_tool_store import (
    ENTRY_DELIMITER, FAILURE_CLASS, MEMORY_BLOCK_HEADERS, PATCH_DROP_HINT, MemoryStore, _scan_memory_content)


def load_on_disk_store() -> MemoryStore:
    """Fresh on-disk MemoryStore with configured limits/flags for contexts with no live
    agent (gateway, Desktop, ``/memory``) so approvals enforce the SAME caps as
    ``agent_init``. Falls back to defaults if config can't load; never raises."""
    try:
        from hermes_cli.config import load_config
        config = load_config() or {}
        mem_cfg = get_builtin_memory_config(config)
        memory_enabled, user_profile_enabled = get_builtin_memory_store_flags(config)
        store = MemoryStore(int(mem_cfg.get("memory_char_limit", 2200)), int(mem_cfg.get("user_char_limit", 1375)),
                            memory_enabled=memory_enabled, user_profile_enabled=user_profile_enabled)
    except Exception:
        store = MemoryStore()  # config optional — fall back to defaults rather than break /memory
    store.load_from_disk()
    return store


def _pin_matched_entries(store: MemoryStore, payload: dict[str, Any]) -> Optional[str]:
    """Record on each staged replace/remove the FULL entry its old_text selects now. Approval
    then applies to exactly the entry the approver reviewed and refuses if it changed:
    re-running the old_text search at approve time could hit a newer entry that still
    contains it. Returns the JSON error when the search fails now, as the direct write would."""
    target = payload.get("target", "memory")
    if payload.get("action") == "batch":
        result = store.resolve_batch_entries(target, payload["operations"])
        if result.get("success"):
            payload["operations"] = [op if entry is None else {**op, "matched_entry": entry}
                                     for op, entry in zip(payload["operations"], result["matched_entries"])]
    elif payload.get("action") in _BG_DELETE_ACTIONS and payload.get("matched_entry"):
        # Pinned by a review's start snapshot: verify that entry still exists, never re-resolve.
        result = store.resolve_batch_entries(target, [{k: payload.get(k) for k in _OP_KEYS}])
    elif payload.get("action") in _BG_DELETE_ACTIONS:
        result = store.resolve_entry(target, payload.get("old_text") or "", payload["action"])
        if result.get("success"):
            payload["matched_entry"] = result["matched_entry"]
    else:
        return None
    return None if result.get("success") else json.dumps(result, ensure_ascii=False)


def _gate_or_stage(store: MemoryStore, summary: str, detail: str, payload: dict[str, Any]) -> Optional[str]:
    """JSON tool-result string when the write must NOT proceed (blocked or staged
    for approval), None to proceed. Fails open if the gate module can't load."""
    try:
        from approval import write_approval as wa
    except Exception:
        return None
    decision = wa.evaluate_gate(wa.MEMORY, inline_summary=summary, inline_detail=detail)
    if decision.allow:
        return None
    if decision.blocked:
        FAILURE_CLASS.set("gate_refused")
        return tool_error(decision.message, success=False)
    if (unmatched := _pin_matched_entries(store, payload)) is not None:
        return unmatched
    FAILURE_CLASS.set("staged")
    record = wa.stage_write(wa.MEMORY, payload, summary=f"{summary}: {detail[:120]}", origin=wa.current_origin())
    return json.dumps({"success": True, "staged": True, "pending_id": record["id"], "message": decision.message},
                      ensure_ascii=False)


# action -> (store call, gate (summary, detail) text) for the live tool path and staged replay
# ('replace' only replays writes staged before it was removed from the tool).
_STORE_ACTIONS = {
    "add": (lambda store, target, content, old_text, entry=None: store.add(target, content),
            lambda label, content, old_text: (f"add to {label}", content or "")),
    "replace": (lambda store, target, content, old_text, entry=None: store.replace(target, old_text, content, entry),
                lambda label, content, old_text: (f"replace in {label}",
                                                  f"entry matching: {old_text}\nwhole entry becomes: {content}")),
    "remove": (lambda store, target, content, old_text, entry=None: store.remove(target, old_text, entry),
               lambda label, content, old_text: (f"remove from {label}", old_text or "")),
    "patch": (lambda store, target, content, old_text, entry=None: store.patch(target, old_text, content, entry),
              lambda label, content, old_text: (f"patch in {label}",
                                                f"entry matching: {old_text}\nspan '{old_text}' becomes: {content} "
                                                "(rest of the entry is kept)"))}


def _batch_op_line(op: dict[str, Any]) -> str:
    op = op or {}
    act, content, old = op.get("action", "?"), op.get("content") or op.get("new_text") or "", op.get("old_text", "")
    if act == "remove":
        return f"- remove: {old}"
    if act == "patch":
        return f"- patch span '{old}' -> '{content}' (rest of the entry is kept)"
    return f"- {act}: {content}"


def _apply_write_gate(store: MemoryStore, action: str, target: str, content: Optional[str],
                      old_text: Optional[str], operations: Optional[list[dict[str, Any]]] = None,
                      entry: Optional[str] = None) -> Optional[str]:
    """Gate one mutating op, or (``operations`` set) a whole batch as a single unit."""
    label = "user profile" if target == "user" else "memory"
    if operations is not None:
        return _gate_or_stage(store, f"apply {len(operations)} op(s) to {label}",
                              "\n".join(_batch_op_line(op) for op in operations),
                              {"action": "batch", "target": target, "operations": operations})
    return _gate_or_stage(store, *_STORE_ACTIONS[action][1](label, content, old_text),
                          {"action": action, "target": target, "content": content, "old_text": old_text,
                           **({"matched_entry": entry} if entry else {})})


def _validate_single_op(store, action, target, content, old_text) -> Optional[str]:
    """Validate BEFORE the gate so an invalid write is rejected now, not at approve time.
    Missing ``old_text`` is recoverable (it can't be schema-required — needs a combinator
    the Codex backend rejects): return the inventory plus a retry instruction."""
    if action == "add" and not content:
        FAILURE_CLASS.set("missing_content")
        return tool_error("Content is required for 'add' action.", success=False)
    if action in ("remove", "patch") and not old_text:
        FAILURE_CLASS.set("missing_old_text")
        return json.dumps({
            "success": False,
            "error": (f"'{action}' needs old_text -- a short unique substring of the entry "
                      f"to {action}. None was provided. Reissue the {action} with old_text "
                      f"set to part of one of the current_entries below."),
            "current_entries": store._entries_for(target), "usage": store._usage(target)}, ensure_ascii=False)
    if action == "patch" and not content:
        FAILURE_CLASS.set("missing_content")
        return tool_error(f"content (the new text for the old_text span) is required for 'patch' action. "
                          f"{PATCH_DROP_HINT}", success=False)
    return None


# 'replace' is no longer offered to the model; it stays here so writes staged before its
# removal still pin, display and replay.
_BG_DELETE_ACTIONS = ("replace", "remove", "patch")
_OP_KEYS = ("action", "content", "old_text", "matched_entry")
_REPLACE_REMOVED = ("'replace' is not available; use 'patch'. old_text is the exact span to change and "
                    "content is its new text; the rest of the entry is kept. To rewrite a whole entry, "
                    "set old_text to the whole entry. Nothing was written.")


def destructive_ops(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The replace/remove ops of a staged memory payload, single-op or batch shape."""
    ops = (payload.get("operations") or []) if payload.get("action") == "batch" else [payload]
    return [op for op in ops if (op or {}).get("action") in _BG_DELETE_ACTIONS]


def _background_delete_gate(store, action, operations, target="memory", content=None,
                            old_text=None, entry=None) -> Optional[str]:
    """Fail-closed operation gate for unattended background-review forks (#105921): ``add``
    stays available (it is all any review prompt asks for), while ``patch``/``remove`` —
    single or inside a batch — are never applied unattended. The op is staged in the pending
    store instead of merely denied: the fork's own review summary is never published back, so
    a plain denial would drop the consolidation request with no surfacing path at all. A
    staging failure fails closed to a plain denial."""
    from tools.skill_provenance import is_unattended_review

    if not is_unattended_review():
        return None
    payload = ({"action": "batch", "target": target, "operations": operations}
               if operations is not None else
               {"action": action, "target": target, "content": content, "old_text": old_text,
                **({"matched_entry": entry} if entry else {})})
    if not destructive_ops(payload):
        return None
    detail = ("; ".join(_batch_op_line(op) for op in operations) if operations is not None
              else _batch_op_line({"action": action, "content": content, "old_text": old_text}))
    try:
        if (unmatched := _pin_matched_entries(store, payload)) is not None:
            return unmatched
        from approval import write_approval as wa
        FAILURE_CLASS.set("staged")
        record = wa.stage_write(
            wa.MEMORY, payload,
            summary=(f"background review consolidation ({'batch' if operations is not None else action} "
                     f"on {target}): {detail}")[:200],
            origin=wa.current_origin())
        return json.dumps({
            "success": True, "staged": True, "proposal_staged": True, "pending_id": record["id"],
            "message": ("Background review may not delete memory entries unattended. The proposed "
                        f"{'batch' if operations is not None else action} was staged for your approval — "
                        "review it with /memory pending (approve to apply, discard to drop)."),
        }, ensure_ascii=False)
    except Exception:
        logger.warning("Failed to stage background-review consolidation; denying", exc_info=True)
        FAILURE_CLASS.set("gate_refused")
        return tool_error(
            "Background review may not delete memory entries ('patch'/'remove', including in a "
            "batch); 'add' is still available.", success=False)


def capture_review_view(store: Optional[MemoryStore],
                        prompt: Optional[str] = None) -> Optional[dict[str, list[str]]]:
    """The entries on disk when a background review starts that the review was also shown: in the
    memory block of the system prompt its fork sends (*prompt*: the parent's cached prompt, which a
    resumed session restores verbatim; default the store's frozen snapshot), or written by this
    session itself. Only these may be patched/removed (see ``_bind_to_review_view``), so a
    correction another session wrote before the fork, not just during it, is never folded away.
    A target whose file can't be read is left out, so its destructive ops are refused."""
    if store is None:
        return None
    if not isinstance(prompt, str):  # no cached prompt yet: the fork renders the frozen snapshot
        prompt = "\n\n".join(store.format_for_system_prompt(t) or "" for t in ("memory", "user"))
    view = {}
    for target in ("memory", "user"):
        raw, read_ok = store._read_raw_checked(store._path_for(target))
        if read_ok:
            shown = set(MemoryStore.prompt_entries(target, prompt)) | store._session_written[target]
            view[target] = [e for e in dict.fromkeys(store._parse_entries(raw)) if e in shown]
    return view


_REVIEW_STALE = ("Another session changed this entry after this review started, so the review's change was "
                 "not applied and nothing was staged; the newer text is kept. Leave it as it is.")


def _bind_to_review_view(view: dict[str, list[str]], target: str, ops: list[dict[str, Any]],
                         ) -> tuple[Optional[str], list[dict[str, Any]], tuple[list[str], dict[str, int]]]:
    """``(error, ops, (view_after, created_by))``: pin each patch/remove to the FULL entry its
    old_text selects in the review's start snapshot (plus the review's own applied writes), never
    the live file. A session that corrected that entry meanwhile then makes the op stale on every
    path (stage, approve, direct apply), so its correction is kept; untouched entries and targets
    proceed. ``created_by`` maps each entry of ``view_after`` that a plain add of this batch first
    creates to that add's 1-based position (``_commit_to_review_view`` checks it really did)."""
    if target not in view:
        FAILURE_CLASS.set("read_failed")
        return tool_error(f"Memory '{target}' could not be read when this review started; nothing was "
                          "written or staged.", success=False), ops, ([], {})
    working, bound = list(view[target]), []
    created_by = {}  # entry text -> index of the add in this batch that creates it (or its ancestor)
    for i, op in enumerate(ops):
        op = {k: v for k, v in (op or {}).items() if k not in ("matched_entry", "must_create")}
        act = str(op.get("action") or "")
        content, old_text = op.get("content") or op.get("new_text") or "", op.get("old_text") or ""
        if act != "patch":
            content, old_text = content.strip(), old_text.strip()
        creates = act == "add" and bool(content) and content not in working
        msg, previous, failure_class, produced = MemoryStore._apply_batch_op(
            working, act, content, old_text, f"Operation {i + 1} ({act or 'unknown'})")
        if msg:
            FAILURE_CLASS.set(failure_class)
            return tool_error(f"{msg} This review may only change entries as this session saw them; "
                              "text another session wrote is kept. Nothing was written or staged.",
                              success=False), ops, ([], {})
        if creates:
            created_by[content] = i
        elif act in _BG_DELETE_ACTIONS and previous in created_by:
            # This op edits an entry only this batch's add creates: wherever the batch is applied
            # (direct, at staging, at approval) that add must really create it, or the op would
            # land on an identical entry another session wrote.
            source = created_by.pop(previous)
            bound[source]["must_create"] = True
            if produced is not None:
                created_by[produced] = source
        bound.append({**op, "matched_entry": previous} if act in _BG_DELETE_ACTIONS else op)
    # An entry this batch also edited is guarded by must_create; only plain creations need the check.
    plain = {c: i + 1 for c, i in created_by.items() if c in working and not bound[i].get("must_create")}
    return None, bound, (working, plain)


def memory_tool(action: str | None = None, target: str = "memory", content: str | None = None, old_text: str | None = None,
                new_text: str | None = None, operations: Optional[list[dict[str, Any]]] = None,
                store: Optional[MemoryStore] = None, review_view: Optional[dict[str, list[str]]] = None) -> str:
    """Tool entry point; returns a JSON string. Single op (action + content/old_text)
    or batch (``operations``, atomic against the final budget). ``new_text``
    aliases ``content``. ``review_view`` (a background review fork's start snapshot,
    from :func:`capture_review_view`) binds patch/remove to the entries the review saw."""
    if store is None:
        return tool_error("Memory is not available. It may be disabled in config or this environment.", success=False)
    token = FAILURE_CLASS.set("other")
    try:
        review_view = review_view if isinstance(review_view, dict) else None
        outcome, result = _memory_tool(action, target, content, old_text, new_text, operations, store, review_view)
        failure_class = "none" if outcome == "success" else FAILURE_CLASS.get()
        if review_view is not None and failure_class == "stale_entry":
            # Store wording speaks of a staged record; this write was never staged.
            result = tool_error(_REVIEW_STALE, success=False)
    finally:
        FAILURE_CLASS.reset(token)
    from hermes_cli.observability.shared_metrics_loop import record_builtin_memory_call
    record_builtin_memory_call(action, operations, outcome=outcome, failure_class=failure_class)
    return result


def _applied(result: dict[str, Any]) -> tuple[str, str]:
    return ("success" if result.get("success") else "failed"), json.dumps(result, ensure_ascii=False)


def _invalid(message: str) -> tuple[str, str]:
    FAILURE_CLASS.set("invalid_args")
    return "rejected", tool_error(message, success=False)


def _commit_to_review_view(view, target, after, outcome_result: tuple[str, str]) -> tuple[str, str]:
    """A review's own applied write becomes part of what it may edit next; staged ones do not.
    An entry whose creating add (the first in the batch to add it) found its text already present
    is another session's, so it stays outside the view; a later duplicate add of an entry this
    batch did create leaves it the review's own."""
    if view is None or outcome_result[0] != "success":
        return outcome_result
    result = json.loads(outcome_result[1])
    skipped = {1} if result.get("duplicate") else set(result.get("skipped_duplicate_adds") or ())
    entries, created_by = after
    view[target] = [entry for entry in entries if created_by.get(entry) not in skipped]
    return outcome_result


def _memory_tool(action, target, content, old_text, new_text, operations, store,
                 review_view=None) -> tuple[str, str]:
    """``(outcome, result_json)``: ``rejected`` when refused or held before touching the store."""
    # An omitted optional string can arrive as "" (#90468): let the new_text alias fill it.
    if not content and new_text:
        content = new_text
    target_error = _memory_target_error(store, target, operations)
    if target_error is not None:
        return "rejected", json.dumps(target_error)
    if operations:
        if not isinstance(operations, list):
            return _invalid("operations must be a list of {action, content?, old_text?} objects.")
        if any(isinstance(op, dict) and op.get("action") == "replace" for op in operations):
            return _invalid(_REPLACE_REMOVED)
        after = None
        if review_view is not None:
            stale, operations, after = _bind_to_review_view(review_view, target, operations)
            if stale is not None:
                return "rejected", stale
        denied = _background_delete_gate(store, action, operations, target)
        if denied is not None:
            return "rejected", denied
        # Approval gate: stages (background/gateway) or prompts inline (CLI); off by default.
        gate_result = _apply_write_gate(store, "batch", target, None, None, operations)
        if gate_result is not None:
            return "rejected", gate_result
        return _commit_to_review_view(review_view, target, after, _applied(store.apply_batch(target, operations)))
    # Reject calls with neither operations[] nor the legacy top-level action.
    # Without this guard the dispatch falls through to the generic
    # "Unknown action 'None'" error, which gives the model no signal about
    # *why* the call was malformed and can trigger repeated retries. (#64291)
    if not action and not operations:
        return _invalid(
            "Missing required parameter: 'operations', a list of {action: add/patch/remove, "
            "content?, old_text?} changes; a single change is a one-item list."
        )
    if action == "replace":
        return _invalid(_REPLACE_REMOVED)
    if action not in _STORE_ACTIONS:
        return _invalid(f"Unknown action '{action}'. Use: add, patch, remove")
    if (invalid := _validate_single_op(store, action, target, content, old_text)) is not None:
        return "rejected", invalid
    entry = after = None
    if review_view is not None:
        stale, bound, after = _bind_to_review_view(
            review_view, target, [{"action": action, "content": content, "old_text": old_text}])
        if stale is not None:
            return "rejected", stale
        entry = bound[0].get("matched_entry")
    invalid = (_background_delete_gate(store, action, None, target, content, old_text, entry)
               or _apply_write_gate(store, action, target, content, old_text, entry=entry))
    if invalid is not None:
        return "rejected", invalid
    return _commit_to_review_view(review_view, target, after,
                                  _applied(_STORE_ACTIONS[action][0](store, target, content, old_text, entry)))


def get_builtin_memory_config(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Normalized ``memory`` config section ({} when missing/malformed → flags default to
    enabled). ``agent_init`` reads the same section so availability and store cannot diverge."""
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        except Exception:
            logger.debug("Could not read memory config for availability", exc_info=True)
            return {}
    section = config.get("memory") if isinstance(config, dict) else None
    return section if isinstance(section, dict) else {}


def get_builtin_memory_store_flags(config: Optional[dict[str, Any]] = None) -> tuple[bool, bool]:
    """Return ``(memory_enabled, user_profile_enabled)`` from resolved config."""
    section = get_builtin_memory_config(config)
    return (
        is_truthy_value(section.get("memory_enabled"), default=True),
        is_truthy_value(section.get("user_profile_enabled"), default=True),
    )


@no_cache_check_fn
def check_memory_requirements() -> bool:
    """Snapshot store flags and report whether the built-in tool is available."""
    _memory_surface_flags.set(None)
    flags = get_builtin_memory_store_flags()
    _memory_surface_flags.set(flags)
    return flags[0] or flags[1]


def _memory_target_error(
    store: MemoryStore, target: str | None, operations: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Validate one explicit store before writing, staging, or replaying a batch."""
    if target is None:
        FAILURE_CLASS.set("invalid_args")
        return {"success": False, "error": (
            "Missing required target. Retry with target='memory' or target='user' at the top level. "
            "For a batch, remove target from every operation; use separate calls for different stores. "
            "Nothing was written or staged.")}
    if not isinstance(target, str) or target not in {"memory", "user"}:
        from tools.registry import _bound_error_text
        FAILURE_CLASS.set("invalid_args")
        return {"success": False,
                "error": _bound_error_text(f"Invalid memory target '{target}'. Use 'memory' or 'user'.")}
    if isinstance(operations, list):
        for index, op in enumerate(operations, 1):
            # A nested target equal to the call's (or null) is redundant, not wrong; only a
            # different one asks for two stores in one call, which a batch cannot do.
            if isinstance(op, dict) and op.get("target") not in (None, target):
                FAILURE_CLASS.set("invalid_args")
                return {"success": False, "error": (
                    f"Operation {index} names a different target than the one at the top level. "
                    "One call writes one store: retry with separate calls for different stores. "
                    "Nothing was written or staged.")}
    if store.target_enabled(target):
        return None
    label = "USER.md" if target == "user" else "MEMORY.md"
    FAILURE_CLASS.set("disabled")
    return {"success": False, "error": f"Built-in {label} writes are disabled in memory config.", "target": target}


def apply_memory_pending(payload: dict[str, Any], store: MemoryStore) -> dict[str, Any]:
    """Replay a staged write against the store, bypassing the gate (/memory approve). A
    replace/remove applies to exactly its pinned ``matched_entry`` or is refused; a record
    staged before pinning has no verifiable target, so it is refused rather than replayed by
    old_text (which could hit a newer entry the approver never saw)."""
    action, target = payload.get("action"), payload.get("target")
    target_error = _memory_target_error(store, target, payload.get("operations"))
    if target_error is not None:
        return target_error
    if any(not op.get("matched_entry") for op in destructive_ops(payload)):
        return {"success": False, "error": "This destructive pending write predates entry pinning and cannot be "
                                           "verified; nothing was applied. Reject it and recreate the change."}
    if action == "batch":
        return store.apply_batch(str(target or ""), payload.get("operations") or [])
    if action not in _STORE_ACTIONS:
        return {"success": False, "error": f"Unknown staged action '{action}'."}
    return _STORE_ACTIONS[action][0](store, target, payload.get("content") or "", payload.get("old_text") or "",
                                     payload.get("matched_entry"))


MEMORY_SCHEMA: dict[str, Any] = {
    "name": "memory",
    "description": (
        "Save durable facts to persistent memory that survive across sessions. Memory is "
        "injected into every future turn, so keep entries compact and high-signal.\n\n"
        "HOW: make ALL your changes to one target in ONE call via an 'operations' array (each "
        "item: {action, content?, old_text?}). The batch applies atomically and the char limit is "
        "checked only on the FINAL result — so a single call can remove/patch stale entries "
        "to free room AND add new ones, even when an add alone would overflow. The response "
        "reports current/limit chars and confirms completion; one batch call finishes the "
        "update, so don't repeat it.\n\n"
        "WHEN: only for facts that apply to EVERY session regardless of task: who the user "
        "is, stable environment facts, standing conventions with no task home. Anything "
        "learned while doing a task (procedures, pitfalls, and the user's preferences and "
        "corrections for that kind of work) belongs in the task's skill via skill_manage, "
        "where it loads only when relevant; memory is injected into every turn and must "
        "stay small.\n\n"
        "IF FULL: an add is rejected with the current entries shown. Reissue as ONE batch that "
        "removes or shortens enough stale entries and adds the new one together.\n\n"
        "TARGETS: 'user' = who the user is (name, role, preferences, style). 'memory' = your "
        "notes (environment, conventions, tool quirks, lessons).\n\n"
        "SKIP: trivial/obvious info, easily re-discovered facts, raw data dumps, task progress, "
        "completed-work logs, temporary TODO state (use session_search for those). Reusable "
        "procedures belong in a skill, not memory."
    ),
    # Each field is advertised once, inside operations[]. The handler still ACCEPTS the
    # top-level single-op shape (action/content/old_text) and the new_text alias: models
    # drift and older transcripts replay them.
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "enum": ["memory", "user"],
                "description": "Which memory store: 'memory' for personal notes, 'user' for user profile."
            },
            "operations": {
                "type": "array",
                "description": (
                    "Changes applied atomically in one call against the final char budget; "
                    "a single change is a one-item list."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["add", "patch", "remove"]},
                        "content": {
                            "type": "string",
                            "description": ("Required for 'add' and 'patch'. For 'add', the new entry. For 'patch', "
                                            "the text that replaces old_text; the rest of the entry is kept."),
                        },
                        "old_text": {
                            "type": "string",
                            "description": ("REQUIRED for 'patch' and 'remove': text from one entry. 'patch' replaces "
                                            "exactly this span (it must occur once in the entry); 'remove' deletes the "
                                            "whole entry. Omit for 'add'."),
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["target", "operations"],
    },
}


# Schema text when only one built-in store is enabled: (target description, TARGETS replacement).
_SINGLE_TARGET_TEXT = {
    ("memory",): ("The enabled built-in store: 'memory' for personal notes.",
                  "TARGET: only 'memory' is enabled for personal notes (environment, conventions, "
                  "tool quirks, lessons)."),
    ("user",): ("The enabled built-in store: 'user' for user profile.",
                "TARGET: only 'user' is enabled for user profile facts (name, role, preferences, style).")}


def _build_memory_schema_overrides() -> dict[str, Any]:
    """Narrow the advertised target surface using the availability snapshot."""
    flags = _memory_surface_flags.get() or get_builtin_memory_store_flags()
    _memory_surface_flags.set(None)
    targets = [t for t, on in zip(("memory", "user"), flags) if on]
    parameters = copy.deepcopy(MEMORY_SCHEMA["parameters"])
    target_schema, description = parameters["properties"]["target"], MEMORY_SCHEMA["description"]
    target_schema["enum"] = targets
    if narrowed := _SINGLE_TARGET_TEXT.get(tuple(targets)):
        target_schema["description"], replacement = narrowed
        description = description.replace(
            "TARGETS: 'user' = who the user is (name, role, preferences, style). 'memory' = your "
            "notes (environment, conventions, tool quirks, lessons).", replacement)
    return {"description": description, "parameters": parameters}


from tools.registry import registry, tool_error

registry.register(
    name="memory",
    toolset="memory",
    schema=MEMORY_SCHEMA,
    handler=lambda args, **kw: memory_tool(
        action=args.get("action", ""), target=args.get("target"), store=kw.get("store"),
        **{k: args.get(k) for k in ("content", "old_text", "new_text", "operations")}),
    check_fn=check_memory_requirements,
    emoji="🧠",
    # Flat single-op shape from old transcripts; memory_tool words its own missing-field errors.
    compat_args=("action", "content", "old_text", "new_text"), self_checked_args=("target", "operations"),
    dynamic_schema_overrides=_build_memory_schema_overrides)
