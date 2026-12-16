"""User-initiated edit/delete for journey nodes (learned skills + memories).

Node ids (from ``agent.learning_graph``): skills → the skill name; memories →
``memory:<source>:<index>:<fingerprint>`` (``source`` = ``memory`` for MEMORY.md /
``profile`` for USER.md; ``index`` = position in the combined card list, MEMORY.md
first; ``fingerprint`` = digest of the card's text, so the entry the user clicked is
still nameable once the list has shifted). Ids from an older graph carry no
fingerprint and resolve by position alone.
Shared by CLI ``hermes journey``, the TUI ``/journey`` overlay and the desktop.
Deleting a skill *archives* it (``hermes curator restore`` recovers it);
deleting a memory rewrites its file under the memory tool's lock.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any, Callable

_MEMORY_FILES = {"memory": "MEMORY.md", "profile": "USER.md"}
_STORE_TARGETS = {"memory": "memory", "profile": "user"}  # journey source -> MemoryStore target


def parse_node_kind(node_id: str) -> str:
    return "memory" if node_id.startswith("memory:") else "skill"


def _parse_memory_id(node_id: str) -> tuple[str, int, str]:
    """``memory:<source>:<index>[:<fingerprint>]`` → (source, global_index, fingerprint).

    The fingerprint is empty for an id minted before the graph carried one."""
    parts = node_id.split(":")
    try:
        if len(parts) not in (3, 4) or parts[0] != "memory" or parts[1] not in _MEMORY_FILES:
            raise ValueError
        return parts[1], int(parts[2]), parts[3] if len(parts) == 4 else ""
    except ValueError as exc:
        raise ValueError(f"bad memory node id: {node_id!r}") from exc


def _resolve_fingerprint(chunks: list[str], fingerprint: str) -> int | None:
    """Index of the first entry in *chunks* whose text carries *fingerprint*, or None when gone.

    The text names the entry, so a list that shifted under the user (an earlier entry removed
    between the graph being drawn and the edit being submitted) still resolves to the card they
    clicked. Identical entries are one entry to the memory store (it collapses byte-identical
    copies on every mutation), so the first match is the entry.
    """
    from agent.learning_graph import memory_fingerprint

    return next((i for i, chunk in enumerate(chunks) if memory_fingerprint(chunk) == fingerprint), None)


def _locate_memory(node_id: str) -> tuple[Path, list[str], int]:
    """Resolve a memory node id to (file, all §-delimited entries, local index).
    Entries come from ``MemoryStore._read_file`` — the memory tool's own parser. A
    fingerprinted id resolves by the entry's text; a legacy id by position (a profile
    card's local index is its global index minus the MEMORY.md card count). Read-only
    view: mutations resolve the id again INSIDE ``_mutate_memory``'s lock."""
    from hermes_constants import get_hermes_home
    from tools.memory_tool import MemoryStore

    source, gidx, fingerprint = _parse_memory_id(node_id)
    path = get_hermes_home() / "memories" / _MEMORY_FILES[source]
    if not path.exists():
        raise ValueError(f"{path.name} not found")
    chunks = MemoryStore._read_file(path)
    if fingerprint:
        local = _resolve_fingerprint(chunks, fingerprint)
        if local is None:
            raise ValueError("memory node id is stale — refresh the graph")
        return path, chunks, local
    from agent.learning_graph import _memory_cards

    cards = _memory_cards()
    if not 0 <= gidx < len(cards):
        raise IndexError(f"memory index {gidx} out of range")
    if cards[gidx].get("source") != source:
        raise ValueError("memory node id is stale — refresh the graph")
    local = gidx if source == "memory" else gidx - sum(1 for c in cards if c.get("source") == "memory")
    if not 0 <= local < len(chunks):
        raise ValueError("memory node id is stale — refresh the graph")
    return path, chunks, local


def _mutate_memory(node_id: str, replacement: str | None) -> dict[str, Any]:
    """Replace (or, with ``replacement=None``, remove) the entry *node_id* names, through
    ``MemoryStore._mutate`` — the memory tool's cross-process lock, re-read under lock and
    drift guard (``.bak`` snapshot + refusal when the file wouldn't round-trip). The file is
    shared with the live agent, so a read-modify-write from an unlocked snapshot silently
    dropped whatever the agent stored in between and reformatted hand-edited files
    (#119668). The id is resolved to its entry text INSIDE the lock and matched by exact
    text against the store's re-read entries; a target gone under the lock is refused."""
    from tools.memory_tool import load_on_disk_store

    source, _, _ = _parse_memory_id(node_id)
    name = _MEMORY_FILES[source]
    message = f"deleted memory from {name}" if replacement is None else f"updated memory in {name}"

    removed = ""

    def _apply(entries, limit):
        nonlocal removed
        from tools.memory_tool import ENTRY_DELIMITER
        from tools.memory_tool_store import _error

        _, chunks, local = _locate_memory(node_id)
        text = chunks[local].strip()
        if text not in entries:
            return {"success": False, "error": "memory node id is stale — refresh the graph"}
        idx = entries.index(text)
        if replacement is None:
            removed = text
        new_entries = entries[:idx] + ([] if replacement is None else [replacement]) + entries[idx + 1:]
        # Same cap the memory tool enforces on replace (never on remove: deleting is how a file
        # already over its total gets back under it).
        if replacement is not None and (total := len(ENTRY_DELIMITER.join(new_entries))) > limit:
            return _error(f"Replacement would put memory at {total:,}/{limit:,} chars. Shorten the new content.",
                          "over_budget")
        return new_entries, message

    result = load_on_disk_store()._mutate(_STORE_TARGETS[source], _apply)
    if not result.get("success"):
        return {"ok": False, "message": result.get("error", f"{name} write failed")}
    if replacement is not None:
        return {"ok": True, "message": message}
    # Search only after the write succeeds and releases the file lock. Use the
    # exact entry selected inside it, not a second lookup by a shifting index.
    receipt = forget_receipt(name, removed, result.get("drift_backup"))
    return {"ok": True, "message": _receipt_message(receipt), "receipt": receipt}


def _clear_skill_cache() -> None:
    try:
        from agent.prompt_builder import clear_skills_system_prompt_cache
        clear_skills_system_prompt_cache(clear_snapshot=True)
    except Exception:
        pass


def _dispatch(node_id: str, memory_fn: Callable, skill_fn: Callable, *args) -> dict[str, Any]:
    try:
        return (memory_fn if parse_node_kind(node_id) == "memory" else skill_fn)(node_id, *args)
    except (ValueError, IndexError) as exc:
        return {"ok": False, "message": str(exc)}


# ── Inspect (edit prefill) ──────────────────────────────────────────────────

def node_detail(node_id: str) -> dict[str, Any]:
    """Current content for an edit prefill. ``content`` is the full SKILL.md
    (skills) or the raw memory chunk (memories)."""
    return _dispatch(node_id, _memory_detail, _skill_detail)


def _memory_detail(node_id: str) -> dict[str, Any]:
    _, chunks, local = _locate_memory(node_id)
    body = chunks[local].strip()
    return {"ok": True, "kind": "memory", "id": node_id, "label": body.splitlines()[0][:80], "content": body}


def _skill_detail(node_id: str) -> dict[str, Any]:
    from tools.skill_manager_tool import _find_skill
    found = _find_skill(node_id)
    if not found:
        return {"ok": False, "message": f"skill '{node_id}' not found"}
    skill_md = Path(found["path"]) / "SKILL.md"
    if not skill_md.exists():
        return {"ok": False, "message": f"SKILL.md missing for '{node_id}'"}
    return {"ok": True, "kind": "skill", "id": node_id, "label": node_id, "content": skill_md.read_text(encoding="utf-8-sig")}


# ── Delete ──────────────────────────────────────────────────────────────────

def delete_node(node_id: str) -> dict[str, Any]:
    return _dispatch(node_id, _delete_memory, _delete_skill)


def _delete_skill(name: str) -> dict[str, Any]:
    from tools import skill_usage
    # Pin must be respected by autonomous maintenance. The curator already skips pinned skills from every
    # auto-transition; the background review fork is the same kind of autonomous, no-user-present actor, so
    # it must not write to a pinned skill either (issue #25839). This is stricter than the foreground
    # ``_pinned_guard`` (which only blocks deletion) precisely because there is no user in the loop to
    # consent to an edit here.
    if skill_usage.get_record(name).get("pinned"):
        return {"ok": False, "message": f"'{name}' is pinned — unpin it first (hermes curator unpin {name})"}
    ok, message = skill_usage.archive_skill(name)
    if ok:
        _clear_skill_cache()
    return {"ok": ok, "message": f"archived '{name}' — restore with: hermes curator restore {name}" if ok else message}


def _delete_memory(node_id: str) -> dict[str, Any]:
    return _mutate_memory(node_id, None)


_RECEIPT_CHAT_LIMIT = 5
_UNKNOWN = {"status": "unknown", "count": 0, "sessions": []}


def _found(sessions: list[str], count: int | None = None) -> dict[str, Any]:
    count = len(sessions) if count is None else count
    return {"status": "found" if count else "none", "count": count, "sessions": sessions[:_RECEIPT_CHAT_LIMIT]}


def _chats_containing(store: Any, words: str, _text: str) -> dict[str, Any]:
    """Possible matches for the first words, not proof of origin or an exhaustive search."""
    if not store.search.search_available():
        return dict(_UNKNOWN)  # no index to read: an empty result would claim "none" without searching
    # Keep the deleted fact out of slow-search logs and omit snippets from the result.
    hits = store.search.search_messages(f'"{words}"', limit=50, include_inactive=True,
                                        sensitive=True, fields={"session_id", "source", "role"})
    return _found(list(dict.fromkeys(h.session_id for h in hits if getattr(h, "session_id", None))))


_ENTRY_TOUCHED = {"replace": "replaced_entries", "remove": "removed_entries", "patch": "patched_entries"}


def _memory_saves(calls: Any, text: str, target: str) -> list[tuple[str, list[dict]]]:
    """``(call id, ops)`` for each ``memory`` call in one stored assistant row with an op writing exactly ``text``."""
    saves = []
    for call in calls or ():
        fn = (call.get("function") if isinstance(call, dict) else None) or {}
        if fn.get("name") != "memory" or not call.get("id"):
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(args, dict) or args.get("target", "memory") != target:
            continue
        ops = args.get("operations") if isinstance(args.get("operations"), list) else [args]
        ops = [op if isinstance(op, dict) else {} for op in ops]
        if any(op.get("action") in ("add", "replace") and op.get("content") == text for op in ops):
            saves.append((call["id"], ops))
    return saves


def _own_result(rows: Any, anchor_at: int, call_id: str) -> Any:
    """The parsed result answering this call: the first tool row with its id AFTER the calling row and
    before the next user or assistant row. A reused id's result from another turn answers another call."""
    for row in rows[anchor_at + 1:]:
        if row.role != "tool":
            return None
        if row.tool_call_id == call_id:
            try:
                return json.loads(row.content)
            except (TypeError, ValueError):
                return None
    return None


def _kept_save(result: Any, ops: list[dict], text: str) -> bool:
    """The result shows an op saved ``text`` and no later op in the same call took it back out.

    A later replace/remove/patch counts as safe only when the result names the entry it touched and
    that entry is not ``text``; an unnamed one could have been this entry, so it is no confirmation."""
    if not isinstance(result, dict) or result.get("success") is not True or result.get("staged"):
        return False
    if "already exists" in str(result.get("message") or ""):
        return False  # the add was a no-op; this call did not save it
    # A batch add is a save only when the result lists its no-op adds and this op is not one; a
    # result from before that list existed cannot tell a duplicate from a save. The single-add
    # shape says which it was in its message.
    duplicates = result.get("duplicate_adds")
    single_add = result.get("message") == "Entry added."
    # op number (1-based, as the result keys it) -> full entry each replace/remove/patch selected
    touched_by = {act: v if isinstance(v := result.get(key), dict) else {} for act, key in _ENTRY_TOUCHED.items()}
    for at, op in enumerate(ops, 1):
        if op.get("action") not in ("add", "replace") or op.get("content") != text:
            continue
        if op["action"] == "add" and not single_add and (not isinstance(duplicates, list) or at in duplicates):
            continue
        touched = [touched_by[o["action"]].get(str(i)) for i, o in enumerate(ops[at:], at + 1)
                   if o.get("action") in touched_by]
        if all(t is not None and t != text for t in touched):
            return True
    return False


def _origin_chats(store: Any, words: str, text: str, target: str) -> dict[str, Any]:
    """Chats where a successful ``memory`` call saved exactly this text: a stored record, not a guess.

    Candidates come from the search index (assistant rows); each is confirmed against the stored call
    arguments and that call's own result. Saves the index misses, or patches that produced this text,
    are not found, so ``none`` means "no confirmed save", never "it came from nowhere"; an ambiguous
    record is left unconfirmed rather than guessed."""
    if not store.search.search_available():
        return dict(_UNKNOWN)
    hits = store.search.search_messages(f'"{words}"', role_filter=["assistant"], limit=50, include_inactive=True,
                                        sensitive=True, fields={"id", "session_id"})
    sessions = []
    for hit in hits:
        if not hit.session_id or hit.message_id is None or hit.session_id in sessions:
            continue
        rows = store.messages.read_around(hit.session_id, hit.message_id, window=8).window
        at = next((i for i, r in enumerate(rows) if r.id == hit.message_id), None)
        if at is not None and any(_kept_save(_own_result(rows, at, cid), ops, text)
                                  for cid, ops in _memory_saves(rows[at].tool_calls, text, target)):
            sessions.append(hit.session_id)
    return _found(sessions)


def _prompt_holders(store: Any, _words: str, text: str) -> dict[str, Any]:
    """Chats whose saved system prompt still carries the entry as whole lines (exact match)."""
    count, ids = store.sessions.stored_prompt_line_holders(text, limit=_RECEIPT_CHAT_LIMIT)
    return _found(list(ids), count)


def _session_records(text: str, target: str) -> dict[str, dict[str, Any]]:
    """Each lookup reports ``found``/``none`` only when it ran; ``unknown`` when it could not."""
    from hermes_constants import get_hermes_home

    lookups = {"chats": _chats_containing, "origin": partial(_origin_chats, target=target), "prompts": _prompt_holders}
    out = {name: dict(_UNKNOWN) for name in lookups}
    words = " ".join(text.replace('"', " ").split()[:12])
    if not words or not (get_hermes_home() / "state.db").exists():
        return out
    try:
        from persistence_assembly import open_persistence_reader

        with open_persistence_reader(get_hermes_home()) as store:
            for name, lookup in lookups.items():
                try:
                    out[name] = lookup(store, words, text)
                except Exception:  # health: allow BLE001 -- deletion committed; one failed lookup stays unknown, its traceback may expose the text
                    out[name] = dict(_UNKNOWN)
    except Exception:  # health: allow BLE001 -- deletion committed; an unreadable store leaves every lookup unknown
        return {name: dict(_UNKNOWN) for name in lookups}
    return out


def _external_memory_provider() -> str | None:
    """The configured external memory provider (``memory.provider``), or "" for built-in only."""
    try:
        from agent.memory_provider import is_core_memory_provider
        from hermes_cli.config import load_config

        provider = str(((load_config() or {}).get("memory") or {}).get("provider") or "").strip()
        return "" if is_core_memory_provider(provider) else provider
    except Exception:  # health: allow BLE001 -- optional provider diagnostics must not turn a committed delete into a failure
        return None


def _review_actions(records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Separate cleanups the user may run after reviewing. Never run here: nothing else is deleted."""
    actions = []
    for sid in records["prompts"]["sessions"]:
        actions.append({"kind": "refresh_prompt", "session": sid,
                        "command": f"hermes sessions refresh-prompts --session {sid}",
                        "effect": "rebuilds this chat's saved prompt from current memory on its next turn; history kept"})
    chats = list(dict.fromkeys(records["origin"]["sessions"] + records["chats"]["sessions"]))
    if chats:
        actions.append({"kind": "review_chats", "sessions": chats, "command": "hermes sessions browse",
                        "effect": "review only; a chat is removed only if you delete it there"})
    return actions


def forget_receipt(file_name: str, text: str, backup: str | None = None) -> dict[str, Any]:
    """What one memory delete removed, and what it left in place."""
    provider = _external_memory_provider()
    records = _session_records(text, "user" if file_name == "USER.md" else "memory")
    return {
        "removed": {"file": file_name},
        **records,
        "openChats": "unchanged; resumed chats may reuse saved prompts",
        # Journey writes the file directly; no provider hook runs, so its copy is untouched.
        "provider": ({"name": "", "status": "unknown"} if provider is None else
                     {"name": provider, "status": "not_contacted"} if provider else None),
        "backup": backup,
        "review": _review_actions(records),
    }


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _receipt_message(receipt: dict[str, Any]) -> str:
    chats, origin, prompts = receipt["chats"], receipt["origin"], receipt["prompts"]
    parts = [f"Removed one entry from {receipt['removed']['file']}. Chats are unchanged."]
    if origin["status"] == "found":
        parts.append(f"Saved in {_plural(origin['count'], 'chat', 'chats')} (stored memory call): "
                     f"{', '.join(origin['sessions'])}.")
    elif chats["status"] == "found":
        parts.append(f"Found {_plural(chats['count'], 'possible chat match', 'possible chat matches')} "
                     "in up to 50 message hits. Origin unknown.")
    if chats["status"] == "unknown" and origin["status"] == "unknown":
        parts.append("Could not check saved chats.")
    elif chats["status"] == "none" and origin["status"] != "found":
        parts.append("No matching messages found.")
    if prompts["status"] == "found":
        parts.append(f"{_plural(prompts['count'], 'saved chat prompt still holds', 'saved chat prompts still hold')} "
                     f"it until refreshed: {', '.join(prompts['sessions'])}"
                     f"{' and more' if prompts['count'] > len(prompts['sessions']) else ''}. "
                     "Refresh one with hermes sessions refresh-prompts --session ID.")
    elif prompts["status"] == "unknown":
        parts.append("Could not check saved chat prompts.")
    if any(a["kind"] == "review_chats" for a in receipt["review"]):
        parts.append("Review separately with hermes sessions browse in this profile.")
    parts.append("Resumed chats and other memory files may still contain it.")
    if receipt["provider"] and receipt["provider"]["status"] == "unknown":
        parts.append("Could not check the provider configuration. No external deletion was requested.")
    elif receipt["provider"]:
        parts.append(f"{receipt['provider']['name']} was not asked to forget it and may still recall it.")
    else:
        parts.append("External memory was not changed.")
    if receipt["backup"]:
        parts.append(f"A safety copy holding it remains at {receipt['backup']}.")
    return " ".join(parts)


# ── Edit ────────────────────────────────────────────────────────────────────

def edit_node(node_id: str, content: str) -> dict[str, Any]:
    return _dispatch(node_id, _edit_memory, _edit_skill, content)


def _edit_skill(name: str, content: str) -> dict[str, Any]:
    from tools.skill_manager_tool import _edit_skill as _do_edit
    result = _do_edit(name, content)
    if result.get("success"):
        _clear_skill_cache()
        return {"ok": True, "message": f"updated '{name}'"}
    return {"ok": False, "message": result.get("error", "edit failed")}


def _edit_memory(node_id: str, content: str) -> dict[str, Any]:
    _parse_memory_id(node_id)  # id errors win over the empty-body message
    body = content.strip()
    if not body:
        return {"ok": False, "message": "empty memory — use delete to remove it"}
    return _mutate_memory(node_id, body)
