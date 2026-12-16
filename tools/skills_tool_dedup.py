"""skill_view repeat-view dedup registry: per-task cache of (resolved skill name, file_path) ->
digest of the skill_view result served (or the body of an inlined invocation). A byte-identical
repeat returns a short stub — the earlier result or invocation carries the content verbatim.
Content digests need no file
timestamps, so a same-size rewrite in one coarse mtime tick (or on a host whose clock disagrees with
the filesystem's) is never mistaken for "unchanged". Cleared via ``reset_skill_view_dedup()`` on
context compression AND on a committed proactive tool-result prune, because both replace the
original content with a one-line marker. Each entry also keeps the tool call that served it (empty for inlined
invocations), so a view the model received as anything but that whole result (a spill preview, a
guardrail reference stub) is released by that call (``release_replaced_skill_view``); a notice
appended after the whole result keeps it.
"""

import hashlib
import json
import threading
from typing import TypeVar

from hermes_constants import hermes_home_key
from tools.skill_provenance import is_background_review

_Entry = tuple[str, str, int]
_V = TypeVar("_V")

_skill_view_tracker: dict[str, dict[tuple[str, str], _Entry]] = {}
# Builders can know only a route/job ID, so wait for the actual turn to bind these.
# Retain bounded blocks for concurrent turns that inline identical skills.
_pending_inline_blocks: dict[tuple[str, str], tuple[tuple[str, str], _Entry]] = {}
_skill_view_tracker_lock = threading.Lock()
_SKILL_VIEW_DEDUP_CAP = 200
_INLINE_BLOCK_CHAR_CAP = 4 * 1024 * 1024
_KNOWN_INLINE_PREFIXES = (
    "[IMPORTANT: ",
    "[Loaded as part of the ",
)
# Atomic snapshot (min_block_len, unique_guard_prefixes) updated under _skill_view_tracker_lock.
_pending_inline_guard: tuple[int, tuple[str, ...]] = (0, ())

_SKILL_VIEW_DEDUP_MESSAGE = (
    "Skill content unchanged since it was loaded earlier in this "
    "conversation — refer to the earlier skill_view result; it is still "
    "current and complete. (Re-issued after context compression, this "
    "returns the full content again.)")

_SKILL_INLINE_DEDUP_MESSAGE = (
    "Skill content unchanged since it was loaded in the earlier invocation message "
    "in this conversation — refer to that message; it is still current and complete. "
    "After context compression, this returns the full content again.")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _inline_digest(payload: dict, content: str) -> str:
    location = payload.get("skill_dir") or payload.get("path")
    return "inline:" + _digest(json.dumps([None if location is None else str(location), content], ensure_ascii=False))


def _remember(cache: dict[tuple[str, str], _V], key: tuple[str, str], value: _V) -> None:
    cache.pop(key, None)  # re-insert at the end: FIFO eviction keeps the recently served
    cache[key] = value
    while len(cache) > _SKILL_VIEW_DEDUP_CAP:  # FIFO eviction
        del cache[next(iter(cache))]


def _inline_guard_prefix(block: str) -> str:
    for prefix in _KNOWN_INLINE_PREFIXES:
        if block.startswith(prefix):
            return prefix
    return block[:16]


def _refresh_pending_inline_guard() -> None:
    """Recompute the lock-free fast-path guard from _pending_inline_blocks. Caller holds lock."""
    global _pending_inline_guard
    if not _pending_inline_blocks:
        _pending_inline_guard = (0, ())
        return
    min_len = min(len(k[1]) for k in _pending_inline_blocks)
    prefixes = tuple(dict.fromkeys(_inline_guard_prefix(k[1]) for k in _pending_inline_blocks))
    _pending_inline_guard = (min_len, prefixes)


def register_inline_skill_block(block: str, payload: dict, content: str) -> None:
    """Keep a bounded record of the exact rendered block and its served body digest.

    Do not hash the JSON envelope or re-read disk: preprocessing and concurrent edits
    can make either differ from the body actually included in the invocation.
    """
    name = payload.get("name")
    if (not name or not payload.get("success") or payload.get("setup_needed")
            or payload.get("readiness_status") == "setup_needed"):
        return
    key = (str(name), "")
    pending_key = (hermes_home_key(), block)
    entry: _Entry = (_inline_digest(payload, content), "", 0)
    with _skill_view_tracker_lock:
        _remember(_pending_inline_blocks, pending_key, (key, entry))
        while len(_pending_inline_blocks) > 1 and sum(len(k[1]) for k in _pending_inline_blocks) > _INLINE_BLOCK_CHAR_CAP:
            del _pending_inline_blocks[next(iter(_pending_inline_blocks))]
        _refresh_pending_inline_guard()


def bind_inline_skill_views(task_id: str | None, message: str) -> None:
    """Bind only blocks present in THIS turn, under the ID the tool executor will use."""
    if not task_id:
        return
    min_len, prefixes = _pending_inline_guard
    if not prefixes or len(message) < min_len or not any(p in message for p in prefixes):
        return
    if is_background_review():
        return
    home = hermes_home_key()
    with _skill_view_tracker_lock:
        for pending_key, (key, entry) in list(_pending_inline_blocks.items()):
            if pending_key[0] == home and pending_key[1] in message:
                cache = _skill_view_tracker.setdefault(str(task_id), {})
                _remember(cache, key, entry)


def dedup_skill_view(task_id, name, file_path, payload: dict, result: str) -> str | None:
    """Stub a byte-identical result or an identical inlined SKILL.md body in this task;
    otherwise record ``result``'s digest and return None (serve the full result)."""
    # Never dedup setup-needed views: readiness depends on config/env state that
    # changes without the file changing; the model must see the refreshed status.
    if (not task_id or payload.get("setup_needed")
            or payload.get("readiness_status") == "setup_needed"):
        return None
    from approval.context import _approval_tool_call_id

    resolved = str(payload.get("name") or name)
    key = (resolved, file_path or "")
    digest = _digest(result)
    with _skill_view_tracker_lock:
        cache = _skill_view_tracker.setdefault(str(task_id), {})
        entry = cache.get(key)
        inline_match = (
            not file_path
            and entry is not None
            and entry[0] == _inline_digest(payload, str(payload.get("content") or ""))
        )
        if inline_match or (entry is not None and entry[0] == digest):
            return json.dumps({
                "success": True, "status": "unchanged", "name": resolved,
                "file": file_path or "SKILL.md", "dedup": True, "content_returned": False,
                "message": _SKILL_INLINE_DEDUP_MESSAGE if inline_match else _SKILL_VIEW_DEDUP_MESSAGE},
                ensure_ascii=False)
        _remember(cache, key, (digest, _approval_tool_call_id.get(), len(result)))
    return None


def release_replaced_skill_view(task_id, tool_call_id, delivered) -> None:
    """Forget the view ``tool_call_id`` recorded unless ``delivered`` starts with that whole result: a
    spill preview or a reference stub in its place leaves the model without the content a later stub
    would point at, while a guardrail notice appended after it does not."""
    if not tool_call_id:
        return
    with _skill_view_tracker_lock:
        cache = _skill_view_tracker.get(str(task_id)) or {}
        key = next((key for key, (_, call_id, _) in cache.items() if call_id == tool_call_id), None)
        if key is None:
            return
        digest, _, length = cache[key]
        if not isinstance(delivered, str) or _digest(delivered[:length]) != digest:
            del cache[key]


def release_replaced_skill_views(task_id, batch: list[dict], contents_before: list) -> None:
    """``release_replaced_skill_view`` for each row of a batch whose content the turn budget replaced."""
    for message, before in zip(batch, contents_before):
        if message.get("content") is not before:
            release_replaced_skill_view(task_id, message.get("tool_call_id"), message.get("content"))


def reset_skill_view_dedup(task_id: str | None = None) -> None:
    """Clear the dedup cache (all tasks when task_id is None); called on context compression."""
    with _skill_view_tracker_lock:
        if task_id is None:
            _skill_view_tracker.clear()
            _pending_inline_blocks.clear()
            _refresh_pending_inline_guard()
        else:
            _skill_view_tracker.pop(str(task_id), None)
