"""Saved memory changed elsewhere reaches an open conversation as a short list of what changed.

MEMORY.md and USER.md are rendered into the system prompt once and those bytes stay fixed for the prefix cache.
An edit made by another chat, by hand, or by an approved pending write rides the next user message instead.

No separate record is kept of what the model was told. It is recomputed each turn from what the model can see: the
entries in its system prompt, then, in transcript order, its own successful ``memory`` calls and the notes already
sent. A resumed process, an evicted agent, an undone turn and a compaction therefore all start from the truth.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any, Optional

from session_rules.turns import flatten_message_text

_HEAD = ("[System: Saved memory changed after you last saw it in this conversation. What changed is listed below "
         "and supersedes the earlier copy.]")
_LABELS = {"memory": "memory", "user": "user profile"}
_ADDED, _REMOVED, _CHANGED, _ALL = "Added to", "Removed from", "Changed in", "Everything now in"
# Each entry is one JSON string, so a multi-line entry stays on its line and the note can be read back exactly.
_LINE = rf"\n(?:{_ADDED}|{_REMOVED}|{_CHANGED}|{_ALL}) (?:{'|'.join(_LABELS.values())}): [^\n]*"
_NOTE_RE = re.compile(rf"\n{{0,2}}({re.escape(_HEAD)}(?:{_LINE})+)")
_ARROW = " -> "


def _swap(entries: list[str], old: Optional[str], new: Optional[str]) -> None:
    """Replace ``old`` with ``new`` in place; without ``old`` append, without ``new`` remove."""
    from tools.memory_tool_store import _masks
    at = entries.index(old) if old in entries else len(entries)
    # Two credentials can share a masked form: each keeps its place, so removing one leaves the other.
    entries[at:at + 1] = [new] if new and (new not in entries or _masks(new)) else []


def _notes(message: dict[str, Any]) -> Iterator[str]:
    """Notes sent with ``message``. One quoted in the text the user typed is not ours."""
    sidecar = message.get("api_content")
    if message.get("role") == "user" and isinstance(sidecar, str) and _HEAD in sidecar:
        typed = flatten_message_text(message.get("content"))
        yield from (note for note in _NOTE_RE.findall(sidecar) if note not in typed)


def _apply_note(known: dict[str, list[str]], note: str) -> None:
    from tools.memory_tool_store import mask_credentials
    decoder = json.JSONDecoder()
    for line in note.split("\n")[1:]:
        head, _, body = line.partition(": ")
        target = next(t for t, label in _LABELS.items() if head.endswith(" " + label))
        value, end = decoder.raw_decode(body)
        if head.startswith(_ALL):
            known[target][:] = map(mask_credentials, value)
            continue
        value = mask_credentials(value)  # a note from before entries were masked
        if head.startswith(_CHANGED):
            _swap(known[target], value, mask_credentials(json.loads(body[end + len(_ARROW):])))
        else:
            _swap(known[target], *((None, value) if head.startswith(_ADDED) else (value, None)))


def _apply_own_write(known: dict[str, list[str]], args: Any, result: Any) -> None:
    """Replay one of this conversation's own ``memory`` calls. A refused or staged write names no target."""
    from tools.memory_tool_store import _disk_text, mask_credentials, prompt_safe_entry
    args, result = json.loads(args) if isinstance(args, str) else args, json.JSONDecoder().raw_decode(result)[0]
    if not result.get("success") or result.get("target") not in known:
        return
    entries, operations = known[result["target"]], args.get("operations")
    for index, op in enumerate(operations or [args], 1):
        def saved(batch_key: str, single_key: str) -> Optional[str]:
            return (result.get(batch_key) or {}).get(str(index)) if operations else result.get(single_key)
        old = (saved("patched_entries", "patched_entry_before") or saved("removed_entries", "removed_entry")
               or saved("replaced_entries", "replaced_entry"))  # ``replace`` survives only in older transcripts
        new = saved("patched_entries_after", "patched_entry_after")
        if op.get("action") in ("add", "replace"):
            new = op.get("content") or op.get("new_text") or ""
        # A batch reports the text before the file trims it and normalizes its line endings.
        # Compared masked, as the prompt and the disk read show it: a note must not repeat a credential.
        old, new = (None if text is None else mask_credentials(_disk_text(text).strip()) for text in (old, new))
        duplicate = index in (result.get("unchanged_operations") or []) if operations else result.get("unchanged")
        if old == new or (op.get("action") == "add" and duplicate and new in entries):
            continue
        _swap(entries, old if old is None or old in entries else prompt_safe_entry(old, result["target"]), new)
    for copy in map(mask_credentials, result.get("merged_entries") or []):  # now equal on disk, which keeps one
        if entries.count(copy) > 1:
            entries.remove(copy)


def _known_entries(prompt: str, messages: list[Any]) -> dict[str, list[str]]:
    """What the model has been told each store holds; a store whose prompt block cannot be read is left out."""
    from tools.memory_tool_store import entries_in_prompt, mask_credentials
    known = {t: [mask_credentials(e) for e in entries] for t in _LABELS if (entries := entries_in_prompt(prompt, t)) is not None}
    calls: dict[Any, Any] = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or ():
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and function.get("name") == "memory":
                calls[call.get("id")] = function.get("arguments")
        try:
            if message.get("role") == "tool" and message.get("tool_call_id") in calls:
                _apply_own_write(known, calls.pop(message["tool_call_id"]), message.get("content"))
            for note in _notes(message):
                _apply_note(known, note)
        except (ValueError, TypeError, AttributeError, KeyError):
            continue  # a shortened tool result: that write is announced once instead
    return known


def _similar(old: str, new: str) -> float:
    a, b = set(old.lower().split()), set(new.lower().split())
    return 2 * len(a & b) / (len(a) + len(b))


def _render(target: str, known: list[str], current: list[str]) -> str:
    """The changed entries, or the whole store when that is shorter."""
    def line(verb: str, *values: Any) -> str:
        return f"\n{verb} {_LABELS[target]}: " + _ARROW.join(json.dumps(v, ensure_ascii=False) for v in values)
    before, after = dict.fromkeys(known), dict.fromkeys(current)
    added, lines = [e for e in after if e not in before], []
    for old in (e for e in before if e not in after):
        new = max(added, key=lambda e: _similar(old, e), default=None)
        if new is not None and _similar(old, new) >= 0.5:
            added.remove(new)
            lines.append(line(_CHANGED, old, new))
        else:
            lines.append(line(_REMOVED, old))
    lines += [line(_ADDED, e) for e in added]
    return min("".join(lines), line(_ALL, current), key=len) if lines else ""


def dropped_changes_note(prompt: str, dropped: list[Any]) -> str:
    """What the messages left out of a shortened replay said changed since ``prompt``, as one note; empty if nothing."""
    before, after = _known_entries(prompt, []), _known_entries(prompt, dropped)
    lines = "".join(_render(target, before[target], known) for target, known in after.items())
    return _HEAD + lines if lines else ""


def stage_memory_note(agent: Any, prompt: Any, messages: list[Any]) -> None:
    """Set this turn's note, empty when the model already knows what is saved. Forks that share a parent's
    transcript are not the user's next message, and a codex_app_server thread takes no ``api_content``. A chat
    that keeps the files out of its prompt gets no note either: every saved entry would read as a new one."""
    agent._memory_note, agent._memory_note_superseded = "", False
    store = getattr(agent, "_memory_store", None)
    if (not store or not prompt or not isinstance(prompt, str) or getattr(agent, "_persist_disabled", False)
            or getattr(agent, "skip_memory_prompt", False)
            or getattr(agent, "api_mode", None) == "codex_app_server"):
        return
    lines = ""
    for target, known in _known_entries(prompt, messages).items():
        current = store.saved_entries(target, known)
        lines += "" if current is None else _render(target, known, current)
    agent._memory_note = _HEAD + lines if lines else ""


def without_memory_note(text: str) -> str:
    return _NOTE_RE.sub("", text) if _HEAD in text else text


def drop_superseded_notes(agent: Any, messages: list[Any]) -> None:
    """Compaction rebuilt the prompt from saved memory: older notes on the kept rows, and this turn's own when its
    context is composed again, must not contradict it."""
    agent._memory_note_superseded = True
    for message in messages:
        if isinstance(message, dict) and any(_notes(message)):
            message["api_content"] = without_memory_note(message["api_content"])
            if isinstance(message.get("content"), list):  # there the sidecar only ever carries the note
                del message["api_content"]


def wire_content(content: Any, sidecar: str) -> Any:
    """What a row's ``api_content`` sends. Parts (an image turn) keep their media: the saved sidecar is their text
    projection plus the note, so only the note is added."""
    if not isinstance(content, list):
        return sidecar
    return [*content, *({"type": "text", "text": note} for note in _NOTE_RE.findall(sidecar)[-1:])]
