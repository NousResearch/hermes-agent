"""MemoryStore — bounded, file-backed curated memory (MEMORY.md / USER.md).
Entries are joined by ``ENTRY_DELIMITER``; budgets are in chars (model-independent).
Module state that tests monkeypatch (``get_memory_dir``, ``fcntl``/``msvcrt``) stays
in ``tools.memory_tool`` and is read lazily."""

import hashlib
import logging
import os
import re
import time
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from utils import atomic_write_text
from approval.threat_patterns import first_threat_message as _first_threat_message
from approval.threat_patterns import scan_for_threats
from tools.context import host_feature_enabled

logger = logging.getLogger("tools.memory_tool")

# Block header prefixes rendered by _render_block; agent/conversation_compression.py
# matches them to detect a leftover block for an emptied target — keep in lockstep.
MEMORY_BLOCK_HEADERS = {
    "memory": "MEMORY (your personal notes)", "user": "USER PROFILE (who the user is)"}

ENTRY_DELIMITER = "\n§\n"


def _disk_text(text: str) -> str:
    """Match universal newline decoding before final deduplication and budgeting."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _final_entries(entries: list[str]) -> list[str]:
    return list(dict.fromkeys(map(_disk_text, entries)))


def _separator_error(entries: list[str]) -> Optional[dict[str, Any]]:
    # Disk reads normalize CRLF and bare CR. A patch can also assemble the
    # separator across the boundary of its replacement and existing text.
    # The joining newline can itself complete a separator in the prior entry.
    # The next write rejoins entries as _parse_entries stripped them, so check that form too.
    normalized = list(map(_disk_text, entries))
    if any(rows and ENTRY_DELIMITER.join(rows).split(ENTRY_DELIMITER) != rows
           for rows in (normalized, [entry.strip() for entry in normalized])):
        return _error("A line containing only § is the memory entry separator. "
                      "Use separate add operations or keep § inline. Nothing saved.", "invalid_args")
    return None


def _scan_memory_content(content: str) -> Optional[str]:
    """Error string if *content* matches injection/exfil patterns. Strict scope:
    memory enters the system prompt, so a poisoned entry persists across sessions."""
    return _first_threat_message(content, scope="strict")


_REFRESH_MARKER = "[Native memory refreshed]"


def _refresh_note(blocks: list[str]) -> str:
    return (
        f"{_REFRESH_MARKER}\n"
        "For each file shown, the sanitized state below supersedes that file's "
        "earlier memory block in this conversation.\n\n"
        + "\n\n".join(blocks)
    )


def _sanitize_prompt_entry(entry: str, filename: str, *, warn: bool = True) -> str:
    """Return the prompt-safe view of one native-memory entry."""
    findings = (
        scan_for_threats(entry, scope="strict")
        if entry and not entry.startswith("[BLOCKED:")
        else None
    )
    if not findings:
        return entry
    if warn:
        logger.warning(
            "Memory entry from %s blocked before prompt delivery: %s",
            filename,
            ", ".join(findings),
        )
    return (
        f"[BLOCKED: {filename} entry contained threat pattern(s): {', '.join(findings)}. "
        f"Removed from system prompt; use memory(action=remove, target='{_store_target(filename)}') "
        "to delete the original.]"
    )


# Why the last refusal/failure in this context happened, for the shared metric only (a closed name from
# shared_metrics_contract.MEMORY_OP_FAILURE_CLASSES); never part of the result the model sees.
FAILURE_CLASS: ContextVar[str] = ContextVar("memory_failure_class", default="other")
# Scope version captured inside _mutate() from the exact entries persisted to disk, so concurrent
# writers sharing a MemoryStore cannot overwrite the version reported to external providers.
_LAST_COMMITTED_SCOPE_VERSION: ContextVar[Optional[str]] = ContextVar(
    "memory_last_committed_scope_version", default=None
)
_BACKUP_FAILED = " (BACKUP FAILED — file unchanged on disk)"


def _entries_version(entries: list[str]) -> str:
    joined = ENTRY_DELIMITER.join(entries)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def reset_last_committed_scope_version() -> None:
    _LAST_COMMITTED_SCOPE_VERSION.set(None)


def consume_last_committed_scope_version() -> Optional[str]:
    version = _LAST_COMMITTED_SCOPE_VERSION.get()
    _LAST_COMMITTED_SCOPE_VERSION.set(None)
    return version


def _error(message: str, failure_class: str, **extra) -> dict[str, Any]:
    FAILURE_CLASS.set(failure_class)
    return {"success": False, "error": message, **extra}


def _store_target(filename: str) -> str:
    """The memory tool target that owns a store file, for hints that show the call to make."""
    return "user" if filename == "USER.md" else "memory"


def _drift_error(path: Path, bak_path: str) -> dict[str, Any]:
    """External drift: the file wouldn't round-trip, so flushing would discard content."""
    return _error((
        f"Refusing to write {path.name}: it holds an entry larger than the whole store's char limit, "
        f"i.e. free-form text written without § delimiters (the patch tool, a shell append, a manual "
        f"edit). Rewriting it would lose that text. A snapshot was saved to {bak_path}. Resolve the drift first — "
        f"either rewrite the file as a clean §-delimited list of entries, or move the extra "
        f"content out — then retry. This guard exists to prevent silent data loss (issue #26045)."
    ), "drift", drift_backup=bak_path, remediation=(
        "Open the .bak file, integrate the missing entries into the memory tool with one add op per entry via "
        f"memory(target='{_store_target(path.name)}', operations=[{{action: 'add', content: ...}}]), then remove or "
        "rewrite the original file to a clean state."))


class _ChangedOnDisk(Exception):
    """An outside program saved the memory file after this write read it."""


def _read_failed_error(path: Path) -> dict[str, Any]:
    """Existing-but-unreadable file: saving from an assumed-empty view would wipe it."""
    return _error(
        f"Refusing to write {path.name}: the file exists on disk but could not be read right now "
        f"(temporarily locked by another program, a permission change, invalid/corrupt text encoding, "
        f"or a filesystem error). Treating an unreadable file as empty and saving would wipe existing "
        f"memory, so the write is refused. Nothing was changed — retry in a moment.", "read_failed")


# Typography a model re-types differently from the stored entry: every quote/backtick -> "'",
# every dash/minus -> "-". Plus whitespace runs (re-wrapped lines, NBSP) -> one space.
_MATCH_FOLD = str.maketrans({**dict.fromkeys("\"`\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f", "'"),
                             **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")})


def _normalize_for_match(text: str) -> str:
    """Quote/dash/whitespace-folded form for tolerant old_text matching. Models re-emit an
    entry with straight quotes for curly ones, '-' for an em dash, unwrapped lines, or a
    newline over-escaped to a literal backslash-n, and a byte-exact substring test then
    reports "No entry matched" for an unambiguous target."""
    return " ".join(str(text).replace("\\n", " ").translate(_MATCH_FOLD).split())


def _substring_matches(entries: list[str], old_text: str) -> list[int]:
    """Indices of entries containing *old_text*: byte-exact first, else typography-folded."""
    if exact := [i for i, e in enumerate(entries) if old_text in e]:
        return exact
    needle = _normalize_for_match(old_text)
    if not any(c.isalnum() for c in needle):  # punctuation/space alone would select a whole entry
        return []
    return [i for i, e in enumerate(entries) if needle in _normalize_for_match(e)]


def _find_unique_match(entries: list[str], old_text: str) -> tuple[Optional[int], bool]:
    """``(index, ambiguous)`` for entries matching *old_text*. A whole-entry
    EXACT match (``old_text == entry``) takes absolute priority — substring
    matches are only considered when no entry equals *old_text*, so a short
    entry stays addressable even when its full text is contained inside a
    longer sibling entry (remove('test') vs '...tests pass...'). Exact-duplicate
    matches are safe (first wins); distinct matches → ``(None, True)``."""
    exact = [i for i, e in enumerate(entries) if e == old_text]
    matches = exact or _substring_matches(entries, old_text)
    if len({entries[i] for i in matches}) > 1:
        return None, True
    return (matches[0] if matches else None), False


def _no_match_error(entries: list[str], old_text: str, verb: str, **extra) -> dict[str, Any]:
    """Zero-match error that names the fix: the entries sharing the most words with
    *old_text* (a paraphrased or stale old_text usually still shares most of them), and a
    pointer when old_text spans several entries joined by the delimiter."""
    def _words(text: str) -> set:
        return set(re.findall(r"\w+", text.lower()))
    words = _words(old_text)
    scored = sorted(((len(words & _words(e)) / len(words), i) for i, e in enumerate(entries)) if words else [],
                    key=lambda p: (-p[0], p[1]))
    closest = [entries[i] for score, i in scored[:3] if score >= 0.3]
    hint = (" old_text must come from ONE entry ('§' separates entries); use one op per entry."
            if "§" in old_text else "")
    return _error(f"No entry matched '{old_text}'.{hint} Retry the {verb} with old_text copied verbatim "
                  f"from the intended entry" + (" (closest_entries below)." if closest else "."), "no_match",
                  **({"closest_entries": closest} if closest else {}), **extra)


def _over_limit(new_total: int, limit: int) -> str:
    return f"would put memory at {new_total:,}/{limit:,} chars: free at least {new_total - limit:,} chars"


# Patch content cannot be empty, and 'remove' would drop the sibling facts in the entry.
PATCH_DROP_HINT = "To drop text inside an entry, patch a longer span that contains it; 'remove' deletes the whole entry."


def _provider_hint() -> str:
    # health: allow PLC0415 -- defer provider initialization until oversized-entry guidance is needed
    from agent.memory_provider import is_core_memory_provider
    # health: allow PLC0415 -- tools.memory_tool imports this module at load (cycle)
    from tools.memory_tool import get_builtin_memory_config  # config read failures already return {}
    provider = get_builtin_memory_config().get("provider")
    if not isinstance(provider, str) or is_core_memory_provider(provider):
        return "`hermes memory setup` can add a memory provider that stores long notes outside the prompt."
    # Configured is all the config proves: the provider may have failed to start.
    return (f"Memory provider '{provider.strip()}' is configured; if its tools are available in this session, "
            f"they may hold the full text.")


def _oversized_entry_message(target: str, before: list[str], after: list[str], limit: int) -> Optional[str]:
    """Advice when *after*, the final state of a write, holds a new entry longer than the whole store;
    None otherwise. Compaction can never make it fit, so offer a shorter entry, or for procedural notes
    a skill that loads on demand plus a verified pointer. Profile facts are never sent to a skill."""
    too_long = [e for e in after if len(e) > limit and e not in before]
    if not too_long:
        return None
    rest = [e for e in after if e not in too_long]
    room = limit - len(ENTRY_DELIMITER.join(rest + [""] * len(too_long)))
    one = len(too_long) == 1
    if room < len(too_long):
        space = (f"shortening alone cannot work. Even at one character per entry you need "
                 f"{len(too_long) - room:,} more chars of space including separators.")
    else:
        space = f"{room:,} chars are free for {'the complete entry' if one else 'those entries together'}."
    skill = "" if target == "user" else (
        "If it is a reusable procedure or reference, keep the full text where it loads only when needed: create a "
        "skill with skill_manage, confirm it with skill_view, then add a short pointer entry here (e.g. 'Release "
        "checklist: see skill <name>'). Add the pointer only after the skill exists so memory never points at a "
        "missing note. Do not put personal facts in a skill. ")
    return (f"{'This entry is' if one else 'These entries are'} {' and '.join(f'{len(e):,}' for e in too_long)} chars "
            f"but the whole store holds {limit:,}, so no compaction can make {'it' if one else 'them'} fit. Nothing "
            f"was saved and the text was not truncated. Shorten the proposed text. If you retry with the same other changes "
            f"in place, {space} {skill}{_provider_hint()}")


def _repeated_span_message(old_text: str, count: int) -> str:
    return (f"'{old_text}' appears {count} times in the matched entry, and patch edits one span. "
            f"Include more surrounding text so old_text occurs once.")


def _span_occurrences(text: str, span: str) -> int:
    """Occurrences of *span* in *text*, overlapping ones included: '00' occurs twice in '1000'."""
    return sum(text.startswith(span, i) for i in range(len(text) - len(span) + 1))


def _patch_entry(entry: str, old_text: str, new_text: str, *, singleton: bool) -> tuple[Optional[str], str, str]:
    """``(patched entry, "", "none")``, or ``(None, error, failure class)`` when the span occurs more
    than once in the entry, the edit changes nothing, or the patched entry fails the threat scan.
    Single and batch patches both go through here, so they share one rule."""
    if (count := _span_occurrences(entry, old_text)) > 1:
        return None, _repeated_span_message(old_text, count), "ambiguous"
    if not count:
        return None, ("No exact match for old_text in the selected entry. Copy the exact span from the "
                      "current entry, including spaces, line breaks and punctuation, then retry."), "no_match"
    patched = entry.replace(old_text, new_text, 1)
    if singleton:
        # Match _parse_entries at the entry boundary, never trim a literal
        # span or an intermediate value another operation may select.
        patched = _disk_text(patched.strip())
    if patched == entry:
        return None, f"Patch is a no-op: '{old_text}' -> '{new_text}' leaves the entry unchanged.", "invalid_args"
    if scan_error := _scan_memory_content(patched):
        return None, scan_error, "scan_blocked"
    return patched, "", "none"


def _pinned_index(entries: list[str], matched_entry: str) -> Optional[int]:
    """Index of the exact entry a staged write was reviewed against; None once it is gone (stale)."""
    return entries.index(matched_entry) if matched_entry in entries else None


def _stale_entry_message(entry: str) -> str:
    return (f"Entry changed since it was staged, so this write was not applied: '{entry}' is no longer "
            f"in memory as reviewed. Recreate the change against the current entry or reject it; the "
            f"pending record has been preserved.")


# Optional third value of an _apply closure: a dict merged into the success payload —
# e.g. the full text an entry-level replace overwrote, so a whole-entry write is never
# silent about the loss (#117952). Same convention as _error(**extra).


class MemoryStore:
    """Bounded curated memory with file persistence; one instance per AIAgent.
    ``_system_prompt_snapshot`` is frozen at load time (prefix-cache stable);
    ``memory_entries`` / ``user_entries`` are live state persisted to disk."""

    # Failed consolidation attempts (overflow / zero-match) allowed per turn before
    # a TERMINAL "save skipped" result, so a fragile replace/add can't loop the turn
    # to budget exhaustion and suppress the user's reply.
    # See #42405.
    _MAX_CONSOLIDATION_FAILURES_PER_TURN = 3

    def __init__(self, memory_char_limit: int = 2200, user_char_limit: int = 1375, *,
                 memory_enabled: bool = True, user_profile_enabled: bool = True):
        self.memory_entries: list[str] = []
        self.user_entries: list[str] = []
        self.memory_char_limit, self.user_char_limit = memory_char_limit, user_char_limit
        self.memory_enabled, self.user_profile_enabled = memory_enabled, user_profile_enabled
        self._system_prompt_snapshot: dict[str, str] = {"memory": "", "user": ""}
        # ``None`` means the current disk view has not reached the restored
        # conversation yet. Empty string is a real, delivered empty view.
        self._last_delivered_prompt_view: dict[str, Optional[str]] = {"memory": "", "user": ""}
        self._consolidation_failures = 0  # per turn; reset by reset_consolidation_failures()

    # Per-turn counter of failed at-capacity consolidation attempts; reset at each turn boundary by
    # reset_consolidation_failures() (#42405).
    def target_enabled(self, target: str) -> bool:
        return self.user_profile_enabled if target == "user" else self.memory_enabled

    def reset_consolidation_failures(self) -> None:
        """Call at turn start."""
        self._consolidation_failures = 0

    def _consolidation_failure(self, response: dict[str, Any]) -> dict[str, Any]:
        """Count a consolidation failure: under the per-turn cap return ``response``
        (it says how to retry); past it a TERMINAL result so the model stops looping.

        Once the cap is exceeded, drop the retry instruction and return a TERMINAL result so the model stops
        looping memory calls and proceeds to answer the user — a failed memory side effect must never block
        the turn's reply (#42405).
        """
        self._consolidation_failures += 1
        if self._consolidation_failures <= self._MAX_CONSOLIDATION_FAILURES_PER_TURN:
            return response
        FAILURE_CLASS.set("retry_cap")
        return {"success": False, "done": True, "error": (
            f"Memory consolidation failed {self._consolidation_failures} times this turn. Stop retrying "
            "memory calls — leave memory unchanged for now and continue with your reply to the user. "
            "The fact can be saved in a later turn.")}

    def load_from_disk(self):
        """Load MEMORY.md / USER.md and capture the frozen system-prompt snapshot.
        Threat hits are replaced by a ``[BLOCKED: …]`` placeholder in the SNAPSHOT only;
        live lists keep the raw text so the user can see and remove poisoned entries
        (dropping them silently would hide the attack)."""
        if not host_feature_enabled("builtin_memory"):
            return  # hosted: this profile's MEMORY.md/USER.md are never the agent's

        for target in ("memory", "user"):
            path = self._path_for(target)
            from hermes_constants import mkdir_under_hermes_home

            mkdir_under_hermes_home(path.parent)
            # Deduplicate (order-preserving, first occurrence wins).
            entries = list(dict.fromkeys(self._read_file(path)))
            self._set_entries(target, entries)
            # External writers (MCP bridges, hand edits) can exceed the cap; the limit only fires on
            # add/replace, so the oversized block would silently ride in the prompt while every later
            # add is refused with no visible cause (#10877). Warn; never truncate a user's memories.
            if (count := self._char_count(target)) > (limit := self._char_limit(target)):
                logger.warning("%s exceeds its char limit on load: %d/%d chars. Entries stay loaded; "
                               "further additions are blocked until it is back under the limit.",
                               path.name, count, limit)
            block = self._render_block(
                target, [_sanitize_prompt_entry(e, path.name) for e in entries]
            )
            self._system_prompt_snapshot[target] = block
            self._last_delivered_prompt_view[target] = block

    def _disk_prompt_block(self, target: str) -> Optional[str]:
        """The block a prompt built now would carry; None when the file cannot be read."""
        path = self._path_for(target)
        raw, read_ok = self._read_raw_checked(path)
        if not read_ok:
            return None
        entries = dict.fromkeys(self._parse_entries(raw))
        return self._render_block(target, [_sanitize_prompt_entry(e, path.name, warn=False) for e in entries])

    def restore_delivery_baseline(
        self, system_prompt: str, conversation_history: Any
    ) -> None:
        """Align freshness tracking with a restored conversation's actual view.

        A newly constructed store loads today's disk bytes, but a resumed session
        restores an older frozen system prompt. Replayable freshness sidecars may
        supersede that prompt, so walk them newest-first and use the latest mention
        of each native-memory target as the delivery baseline.
        """
        if not host_feature_enabled("builtin_memory"):
            return  # hosted: this profile's files are never the agent's
        history = conversation_history if isinstance(conversation_history, list) else []
        for target in ("memory", "user"):
            if not self.target_enabled(target):
                continue
            current = self._disk_prompt_block(target)
            if current is None:
                continue  # unreadable is not empty: keep the last delivered view
            row, text = self._latest_refresh(target, history)
            delivered = (self._refresh_shows(target, current, text) if row is not None
                         else self._prompt_shows(target, current, system_prompt))
            self._last_delivered_prompt_view[target] = current if delivered else None

    def _latest_refresh(self, target: str, history: list) -> tuple[Optional[dict], str]:
        """The newest user row whose refresh covers ``target``, and that refresh's text; ``(None, "")`` without one.
        A row can hold several refreshes (``correct_kept_refreshes`` appends): its last one counts."""
        header, empty = MEMORY_BLOCK_HEADERS[target], f"{self._path_for(target).name} is now empty."
        for message in reversed(history):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            parts = content if isinstance(content, list) else [{"text": content}]
            payloads = [p.get("text") for p in parts if isinstance(p, dict)] + [message.get("api_content")]
            for payload in reversed([p for p in payloads if isinstance(p, str)]):
                for text in reversed(payload.split(_REFRESH_MARKER)[1:]):
                    if header in text or empty in text:
                        return message, text
        return None, ""

    def _refresh_block(self, target: str, block: str) -> str:
        filename = self._path_for(target).name
        return self._bounded_freshness_block(target, filename, block) if block else f"{filename} is now empty."

    def _refresh_shows(self, target: str, block: str, text: str) -> bool:
        return self._refresh_block(target, block) in text

    @staticmethod
    def _prompt_shows(target: str, block: str, system_prompt: str) -> bool:
        return block in system_prompt if block else MEMORY_BLOCK_HEADERS[target] not in system_prompt

    def correct_kept_refreshes(self, system_prompt: str, messages: list) -> bool:
        """After compaction rebuilt the prompt, stop an older refresh it kept from overriding that prompt: append
        the prompt's own view to the row holding the refresh. Reads no files. Returns whether the prompt carries
        the loaded view of every enabled file (a retained older prompt does not, and nothing is changed for it)."""
        if not host_feature_enabled("builtin_memory"):
            return False
        targets = [t for t in ("memory", "user") if self.target_enabled(t)]
        if not all(self._prompt_shows(t, self._system_prompt_snapshot[t], system_prompt) for t in targets):
            return False
        stale: dict[int, tuple[dict, list[str]]] = {}
        for target in targets:
            block = self._system_prompt_snapshot[target]
            row, text = self._latest_refresh(target, messages)
            if row is not None and not self._refresh_shows(target, block, text):
                stale.setdefault(id(row), (row, []))[1].append(self._refresh_block(target, block))
        for row, blocks in stale.values():
            note = _refresh_note(blocks)
            if isinstance(row.get("api_content"), str):  # bare text was typed by the user, not sent by us
                row["api_content"] += "\n\n" + note
        return True

    def consume_freshness_context(self) -> str:
        """Return changed native memory as one-shot current-turn context.

        The load-time system-prompt snapshot remains untouched so the provider's
        cached prefix stays byte-stable.  Disk changes instead ride the next genuine
        user message, whose ``api_content`` sidecar is persisted for later replay.
        """
        if not host_feature_enabled("builtin_memory"):
            return ""  # hosted: this profile's files are never the agent's
        changed_blocks = []
        for target in ("memory", "user"):
            if not self.target_enabled(target):
                continue
            path = self._path_for(target)
            raw, read_ok = self._read_raw_checked(path)
            if not read_ok:
                logger.warning(
                    "Could not refresh %s for the current turn; keeping the last delivered view.",
                    path.name,
                )
                continue
            entries = list(dict.fromkeys(self._parse_entries(raw)))
            sanitized_entries = [
                _sanitize_prompt_entry(e, path.name, warn=False) for e in entries
            ]
            block = self._render_block(target, sanitized_entries)
            if block == self._last_delivered_prompt_view[target]:
                continue
            # Log blocked content only when a changed view is actually delivered;
            # unchanged poisoned files otherwise produced a warning every turn.
            for entry in entries:
                _sanitize_prompt_entry(entry, path.name)
            self._last_delivered_prompt_view[target] = block
            changed_blocks.append(self._refresh_block(target, block))

        if not changed_blocks:
            return ""
        return _refresh_note(changed_blocks)

    def _bounded_freshness_block(self, target: str, filename: str, block: str) -> str:
        """Bound an externally oversized file before it enters turn context."""
        max_chars = self._char_limit(target) + 256
        if len(block) <= max_chars:
            return block
        return (
            block[:max_chars].rstrip()
            + f"\n[TRUNCATED: {filename} exceeds its configured character limit.]"
        )

    @staticmethod
    @contextmanager
    def _file_lock(path: Path):
        """Exclusive lock on a separate .lock file so the memory file itself can
        still be atomically replaced."""
        from tools import memory_tool as _mt  # fcntl/msvcrt live (and are patched) there
        fcntl, msvcrt = _mt.fcntl, _mt.msvcrt
        lock_path = path.with_suffix(path.suffix + ".lock")
        from hermes_constants import mkdir_under_hermes_home

        mkdir_under_hermes_home(lock_path.parent)
        if fcntl is None and msvcrt is None:
            yield
            return
        flags = os.O_RDWR | os.O_CREAT
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        raw_fd = os.open(lock_path, flags, 0o600)
        try:
            # The creation mode is filtered through the process umask and does
            # not repair a lock left loose by an older Hermes process. Tighten
            # the opened inode before acquiring the lock so both cases are
            # owner-only. Operating on the fd avoids a path-swap window.
            if hasattr(os, "fchmod"):
                os.fchmod(raw_fd, 0o600)
            fd = os.fdopen(raw_fd, "r+", encoding="utf-8")
        except Exception:
            os.close(raw_fd)
            raise
        with fd:
            def _flock(unlock: bool):
                if fcntl:
                    fcntl.flock(fd, fcntl.LOCK_UN if unlock else fcntl.LOCK_EX)
                elif msvcrt is not None:
                    fd.seek(0)
                    locking = getattr(msvcrt, "locking", None)
                    if callable(locking):
                        mode = getattr(msvcrt, "LK_UNLCK" if unlock else "LK_LOCK", 0)
                        locking(fd.fileno(), mode, 1)
            _flock(False)
            try:
                yield
            finally:
                with suppress(OSError):
                    _flock(True)

    @staticmethod
    def _path_for(target: str) -> Path:
        from tools import memory_tool  # get_memory_dir is monkeypatched there
        return memory_tool.get_memory_dir() / ("USER.md" if target == "user" else "MEMORY.md")

    def _entries_for(self, target: str) -> list[str]:
        return self.user_entries if target == "user" else self.memory_entries

    def committed_version(self, target: str) -> str:
        """Content version of *target*'s committed entries: equal text, equal version, in any
        process. A memory provider that consolidates can skip a scope whose version it has seen."""
        return _entries_version(list(self._entries_for(target)))

    def _set_entries(self, target: str, entries: list[str]):
        setattr(self, "user_entries" if target == "user" else "memory_entries", entries)

    def _char_count(self, target: str) -> int:
        return len(ENTRY_DELIMITER.join(self._entries_for(target)))

    def _char_limit(self, target: str) -> int:
        return self.user_char_limit if target == "user" else self.memory_char_limit

    def _usage(self, target: str) -> str:
        return f"{self._char_count(target):,}/{self._char_limit(target):,}"

    def _usage_pct(self, target: str, current: int) -> str:
        limit = self._char_limit(target)
        return f"{min(100, int((current / limit) * 100)) if limit > 0 else 0}% — {current:,}/{limit:,} chars"

    def _failure_with_entries(self, target: str, message: str) -> dict[str, Any]:
        """Over-budget consolidation failure carrying the live entries so the model can consolidate."""
        return self._consolidation_failure(
            _error(message, "over_budget", current_entries=self._entries_for(target), usage=self._usage(target)))

    def _add_overflow(self, target: str, content: str, limit: int) -> dict[str, Any]:
        """A lone add over budget, legacy or one-item batch: the model has not consolidated yet,
        so the live entries come back (its prompt snapshot may predate other sessions' writes)."""
        entries = self._entries_for(target)
        over = len(ENTRY_DELIMITER.join(entries + [content])) - limit
        if message := _oversized_entry_message(target, entries, entries + [content], limit):
            return self._consolidation_failure(_error(message, "over_budget", usage=self._usage(target)))
        return self._failure_with_entries(target, (
            f"Memory at {self._char_count(target):,}/{limit:,} chars; adding this entry ({len(content)} chars) "
            f"would exceed the limit by {over:,} chars. Retry as ONE 'operations' batch that "
            f"removes or shortens (patch) stale entries from current_entries below to free at least "
            f"{over:,} chars AND adds this entry — the limit is checked only on the batch result."))

    def _batch_failure(self, target: str, message: str, failure_class: str,
                       closest_entries: Optional[list[str]] = None) -> dict[str, Any]:
        """Batch-abort failure WITHOUT ``current_entries``: the store did not change and the
        caller already holds the inventory, so echoing it made each consolidation retry
        grow the context it was invoked to shrink (#97316). A zero-match op carries only
        its few ``closest_entries``."""
        return self._consolidation_failure(
            _error(message + " No operations were applied (batch is all-or-nothing).", failure_class,
                   usage=self._usage(target),
                   **({"closest_entries": closest_entries} if closest_entries else {})))

    def _mutate(self, target: str, mutate, *, skip_drift: bool = False, dropped: tuple | list = ()) -> dict[str, Any]:
        """Lock, re-read from disk, run ``mutate(entries, limit)`` -> ``(new_entries, message)``
        or an error dict, then persist and return the success response. The reload aborts
        on an existing-but-unreadable file (even append-only ``add`` rewrites the whole
        file) and, unless *skip_drift*, refuses a write that adds or rewrites text while an
        entry is over the whole-file limit (it may hold free text a flush would discard). Drift check and parse use the SAME raw snapshot —
        a failed second read used to count as "no drift". The closure may return a
        third value, a dict merged into the success payload (``_error``'s ``**extra``
        convention) — e.g. the full text a replace overwrote (#117952). ANY dict the closure
        returns is passed through verbatim and nothing is persisted: error dicts, or the
        success payload of a read-only closure (``resolve_entry``, ``resolve_batch_entries``).
        *dropped* is filled by the closure with entries a remove named in FULL: once every oversized
        entry is among them, the same write may add text."""
        if not host_feature_enabled("builtin_memory"):
            return {"success": False, "error": "Memory is not available to a hosted agent."}
        path = self._path_for(target)
        with self._file_lock(path):
            raw, read_ok = self._read_raw_checked(path)
            if not read_ok:
                return _read_failed_error(path)
            oversized = not skip_drift and self._has_oversized_entry(target, raw)
            before = list(dict.fromkeys(self._parse_entries(raw)))
            self._set_entries(target, before)
            FAILURE_CLASS.set("other")  # read below: only this closure's refusal counts
            limit = self._char_limit(target)
            result = mutate(self._entries_for(target), limit)
            blocked = oversized and not {e for e in before if len(e) > limit} <= set(dropped)
            if isinstance(result, dict):
                # Over budget beside an oversized entry: that entry is the obstacle, so report
                # the drift (with its snapshot) rather than a budget the model cannot meet.
                if blocked and result.get("success") is False and FAILURE_CLASS.get() == "over_budget":
                    return _drift_error(path, self._drift_backup(target, raw))
                return result
            if error := _separator_error(result[0]):
                return error
            extra_fields = dict(result[2]) if len(result) > 2 else {}
            # An oversized entry is either free text appended without a delimiter or an entry written before the limit was lowered. Pruning is the way
            # back under a lowered limit, so a write that only deletes entries proceeds; one that
            # drops an oversized entry keeps the snapshot first, as it may hold appended text.
            bak = None
            if oversized:
                if blocked and not set(result[0]) <= set(before):
                    return _drift_error(path, self._drift_backup(target, raw))
                if any(len(e) > limit for e in before if e not in result[0]):
                    bak = self._drift_backup(target, raw)
                    if bak.endswith(_BACKUP_FAILED):  # no copy, no delete of possibly glued text
                        return _drift_error(path, bak)
                    extra_fields["drift_backup"] = bak
            from hermes_constants import mkdir_under_hermes_home

            mkdir_under_hermes_home(path.parent)

            def unchanged():  # outside programs take no lock: look once more before dropping text
                if self._read_raw_checked(path) != (raw, True):
                    raise _ChangedOnDisk

            try:
                self._write_file(path, result[0], **({"before_replace": unchanged} if bak else {}))
            except _ChangedOnDisk:
                return _error(f"Refusing to write {path.name}: another program changed it, or it could not be read "
                              "again, while this edit was being saved. The edit was not applied. Re-read the entry, "
                              "then retry.", "drift", drift_backup=bak)
            self._set_entries(target, result[0])
            _LAST_COMMITTED_SCOPE_VERSION.set(_entries_version(result[0]))
            return self._success_response(target, result[1], **extra_fields)

    def add(self, target: str, content: str) -> dict[str, Any]:
        """Append a new entry. Returns error if it would exceed the char limit."""
        content = _disk_text(content.strip())
        if not content:
            return _error("Content cannot be empty.", "missing_content")
        if scan_error := _scan_memory_content(content):
            return _error(scan_error, "scan_blocked")

        def _add(entries, limit):
            if content in entries:
                return self._success_response(target, "Entry already exists (no duplicate added).", unchanged=True)
            if len(ENTRY_DELIMITER.join(entries + [content])) > limit:
                return self._add_overflow(target, content, limit)
            return entries + [content], "Entry added."
        # Append-only: skip the drift guard (appending never clobbers foreign
        # content) but still refuse a failed read — add rewrites the WHOLE file.
        return self._mutate(target, _add, skip_drift=True)

    def replace(self, target: str, old_text: str, new_content: str,
                matched_entry: Optional[str] = None) -> dict[str, Any]:
        """Find the entry containing old_text (whole-entry exact match first) and
        replace the WHOLE entry with new_content — old_text only locates the entry;
        the matched span is not spliced into it."""
        new_content = new_content.strip()
        if not old_text.strip():
            return _error("old_text cannot be empty.", "missing_old_text")
        if not new_content:
            return _error("new_content cannot be empty. Use 'remove' to delete entries.", "missing_content")
        if scan_error := _scan_memory_content(new_content):
            return _error(scan_error, "scan_blocked")
        return self._edit(target, old_text.strip(), new_content, matched_entry)

    def patch(self, target: str, old_text: str, new_text: str,
              matched_entry: Optional[str] = None) -> dict[str, Any]:
        """Find the entry containing *old_text* and replace that one span with *new_text*;
        the rest of the entry is preserved verbatim. This is the partial-edit shape
        ``replace`` deliberately is not (replace overwrites the WHOLE entry). A span that
        occurs more than once in the entry is rejected rather than edited everywhere."""
        if not (old_text or "").strip():
            return _error("old_text cannot be empty.", "missing_old_text")
        if new_text is None or not str(new_text).strip():
            return _error(f"new_text cannot be empty. {PATCH_DROP_HINT}", "missing_content")
        # The span keeps its whitespace: it is part of the text being replaced ("tea " -> "coffee ").
        return self._patch(target, old_text, str(new_text), matched_entry)

    def _patch(self, target: str, old_text: str, new_text: str,
               matched_entry: Optional[str] = None) -> dict[str, Any]:
        """Locked find-and-splice inside the matched entry (#124582)."""
        def _apply(entries, limit):
            idx = self._locate(entries, old_text, "patch", matched_entry)
            if isinstance(idx, dict):
                return idx
            before = entries[idx]
            after, message, failure_class = _patch_entry(before, old_text, new_text, singleton=True)
            if after is None:
                return _error(message, failure_class)
            patched = entries[:idx] + [after] + entries[idx + 1:]
            patched = _final_entries(patched)
            new_total = len(ENTRY_DELIMITER.join(patched))
            if new_total > limit:
                return self._failure_with_entries(target, _oversized_entry_message(target, entries, patched, limit) or (
                    f"Patch would put memory at {new_total:,}/{limit:,} chars. Shorten the new "
                    f"text, or 'remove' other stale or less important entries to make room "
                    f"(see current_entries below), then retry — all in this turn."))
            return patched, "Entry patched.", {
                "patched_entry_before": before, "patched_entry_after": after}
        return self._mutate(target, _apply)

    def remove(self, target: str, old_text: str, matched_entry: Optional[str] = None) -> dict[str, Any]:
        """Remove the entry containing old_text substring."""
        if not old_text.strip():
            return _error("old_text cannot be empty.", "missing_old_text")
        return self._edit(target, old_text.strip(), None, matched_entry)

    def _locate(self, entries: list[str], old_text: str, verb: str, matched_entry: Optional[str] = None):
        """Index of the entry *old_text* selects, or the error dict the edit returns. A write
        staged for approval carries the FULL entry it was reviewed against (*matched_entry*):
        only that exact entry qualifies, so replay never hits a newer entry that still
        contains old_text."""
        if matched_entry is not None:
            idx = _pinned_index(entries, matched_entry)
            return idx if idx is not None else _error(_stale_entry_message(matched_entry), "stale_entry")
        idx, ambiguous = _find_unique_match(entries, old_text)
        if ambiguous:
            return _error(f"Multiple entries matched '{old_text}'. Be more specific.", "ambiguous",
                          matches=[entries[i][:80] + ("..." if len(entries[i]) > 80 else "")
                                   for i in _substring_matches(entries, old_text)])
        if idx is None:
            return self._consolidation_failure(_no_match_error(entries, old_text, verb, current_entries=entries))
        return idx

    def resolve_entry(self, target: str, old_text: str, verb: str, *, content: Optional[str] = None) -> dict[str, Any]:
        """Pin a single selection and check entry boundaries, not the eventual budget.

        An earlier queued removal can free space before this write is approved.
        """
        if verb in ("add", "replace") and content and (error := _scan_memory_content(content)):
            return _error(error, "scan_blocked")

        def _resolve(entries, limit):
            matched = None
            if verb != "add":
                selector = old_text if verb == "patch" else old_text.strip()
                idx = self._locate(entries, selector, verb)
                if isinstance(idx, dict):
                    return idx
                matched = entries[idx]
            if content is not None and verb != "remove":
                working = list(entries)
                message, _, failure, _ = self._apply_batch_op(
                    working, verb, content if verb == "patch" else content.strip(), old_text, "Memory",
                    matched, singleton=True)
                if message:
                    return _error(message, failure)
                if error := _separator_error(_final_entries(working)):
                    return error
            return {"success": True, "matched_entry": matched}
        return self._mutate(target, _resolve, skip_drift=True)

    def _edit(self, target: str, old_text: str, new_content: Optional[str],
              matched_entry: Optional[str] = None) -> dict[str, Any]:
        """Locked replace (``new_content`` set) or remove (None) of the entry matching *old_text*."""
        def _apply(entries, limit):
            idx = self._locate(entries, old_text, "replace" if new_content else "remove", matched_entry)
            if isinstance(idx, dict):
                return idx
            replaced = entries[:idx] + ([] if new_content is None else [new_content]) + entries[idx + 1:]
            if new_content is None:
                return replaced, "Entry removed.", {"removed_entry": entries[idx]}
            replaced = _final_entries(replaced)
            new_total = len(ENTRY_DELIMITER.join(replaced))
            if new_total > limit:
                return self._failure_with_entries(target, _oversized_entry_message(target, entries, replaced, limit) or (
                    f"Replacement {_over_limit(new_total, limit)}. Shorten the new content, or retry as ONE "
                    f"'operations' batch with this replace plus removes/shortenings of other stale entries "
                    f"(see current_entries below) — the limit is checked only on the batch result."))
            return replaced, "Entry replaced.", {"replaced_entry": entries[idx]}
        return self._mutate(target, _apply)

    @staticmethod
    def _apply_batch_op(working: list[str], act: str, content: str, old_text: str, pos: str,
                        matched_entry: Optional[str] = None, *,
                        singleton: bool) -> tuple[Optional[str], Any, str, Optional[str]]:
        """Apply one batch op to *working*; return ``(error message, previous content, failure class,
        patched entry)`` — on a zero-match error the second value is that op's ``closest_entries``
        instead, and the fourth is the entry a patch produced (None for every other op).
        Previous content is captured before each replace/remove, under the store lock.
        It is published only after the entire batch has been validated and persisted.
        A staged op's *matched_entry* selects exactly that entry, as in ``_locate``.
        """
        if act == "add":
            if not content:
                return f"{pos}: content is required.", None, "missing_content", None
            if content not in working:  # idempotent -- skip duplicate, don't fail the batch
                working.append(content)
            return None, None, "none", None
        if act not in ("replace", "remove", "patch"):
            return f"{pos}: unknown action. Use add, patch, or remove.", None, "invalid_args", None
        if not old_text.strip():
            return f"{pos}: old_text is required.", None, "missing_old_text", None
        if act == "replace" and not content:
            return (f"{pos}: content is required — set this operation object's own 'content' to the COMPLETE "
                    f"new entry (or use action='remove' to delete)."), None, "missing_content", None
        if act == "patch" and not content.strip():
            return (f"{pos}: content is required — set this operation object's own 'content' to the new "
                    f"text for the old_text span. {PATCH_DROP_HINT}"), None, "missing_content", None
        if matched_entry is not None:
            idx = _pinned_index(working, matched_entry)
            if idx is None:
                return f"{pos}: {_stale_entry_message(matched_entry)}", None, "stale_entry", None
        else:
            idx, ambiguous = _find_unique_match(working, old_text)
            if ambiguous:
                return (f"{pos}: '{old_text}' matched multiple distinct entries -- be more specific.", None,
                        "ambiguous", None)
            if idx is None:
                miss = _no_match_error(working, old_text, act)
                return f"{pos}: {miss['error']}", miss.get("closest_entries"), "no_match", None
        previous_content = working[idx]
        if act != "patch":
            working[idx:idx + 1] = [content] if act == "replace" else []
            return None, previous_content, "none", None
        patched, message, failure_class = _patch_entry(previous_content, old_text, content, singleton=singleton)
        if patched is None:
            return f"{pos}: {message}", None, failure_class, None
        working[idx:idx + 1] = [patched]
        return None, previous_content, "none", patched

    def apply_batch(self, target: str, operations: list[dict[str, Any]]) -> dict[str, Any]:
        """Apply add/replace/remove ops atomically against the FINAL budget, so one call
        can free space and add entries. All-or-nothing: any malformed / unmatched op or
        an over-limit result writes NOTHING and returns the first failure. Aborts do not
        echo ``current_entries`` — the store is unchanged and the model already has it."""
        return self._batch(target, operations, commit=True)

    def resolve_batch_entries(self, target: str, operations: list[dict[str, Any]]) -> dict[str, Any]:
        """Dry-run ``apply_batch`` under the lock without persisting: the same content scan,
        op walk, empty-store and budget checks, so it fails exactly where the direct batch
        would; on success ``{"success": True, "matched_entries": [...]}`` — per op, the FULL
        entry its replace/remove selects now (None for add), in batch order."""
        return self._batch(target, operations, commit=False)

    def _batch(self, target: str, operations: list[dict[str, Any]], *, commit: bool) -> dict[str, Any]:
        from tools.memory_tool import _memory_target_error
        if target_error := _memory_target_error(self, target, operations):
            return target_error
        if not operations:
            return _error("operations list is empty.", "invalid_args")
        ops = [op or {} for op in operations]
        # Scan every add/replace content BEFORE touching disk -- one poisoned op rejects the batch.
        for i, op in enumerate(ops):
            scan_error = op.get("action") in {"add", "replace"} and op.get("content") and _scan_memory_content(op["content"])
            if scan_error:
                return _error(f"Operation {i + 1}: {scan_error}", "scan_blocked")

        dropped: list[str] = []

        def _apply(entries, limit):
            working = list(entries)  # only committed if the whole batch validates
            matched = []  # per op, the entry a replace/patch/remove selected (None for add)
            produced = {}  # 1-based op index -> the entry a patch produced
            unchanged = []  # 1-based indices of adds whose entry was already present
            for i, op in enumerate(ops):
                act = str(op.get("action") or "")
                content, old_text = op.get("content") or op.get("new_text") or "", op.get("old_text") or ""
                if act != "patch":  # whole-entry actions; a patch span keeps its whitespace
                    content, old_text = content.strip(), old_text.strip()
                    # Only a singleton has no later selector that needs the literal spelling.
                    if len(ops) == 1:
                        content = _disk_text(content)
                if act == "add" and content and content in working:
                    unchanged.append(i + 1)
                msg, previous_content, failure_class, after = self._apply_batch_op(
                    working, act, content, old_text, f"Operation {i + 1} ({act or 'unknown'})",
                    op.get("matched_entry"), singleton=len(ops) == 1)
                if msg:  # a failed op's second value is its closest_entries (or None)
                    return self._batch_failure(target, msg, failure_class, closest_entries=previous_content)
                matched.append(previous_content)
                # A short old_text may match an entry that outside text was glued onto since the caller read it.
                if act == "remove" and previous_content in (old_text, op.get("matched_entry")):
                    dropped.append(previous_content)
                if after is not None:
                    produced[i + 1] = after
            if entries and not working and not (len(ops) == 1 and ops[0].get("action") == "remove"):
                # #103419: a consolidation batch that removes the last entry would
                # commit an empty file as a normal successful write. Refuse; a batch of
                # exactly one remove is the deliberate single delete (operations[] is the
                # memory tool's only advertised shape), and unattended forks never get
                # that far: the #105921 delete gate stages their removes.
                label = self._path_for(target).name
                return self._batch_failure(target, (
                    f"Refusing to empty {label}: this batch would remove every entry from a "
                    f"previously non-empty store. Keep at least one entry — merge overlapping "
                    f"entries into a shorter one instead of removing the last one. To delete the "
                    f"final entry deliberately, remove it alone in a one-item batch."), "would_empty")
            # Match reload order only after every op has seen the full working list.
            working = _final_entries(working)
            new_total = len(ENTRY_DELIMITER.join(working))  # budget check against the FINAL state only
            # A remove-only batch or a lone duplicate add never grows the store, so like the
            # legacy remove/add it is not refused for excess left by a lowered cap.
            grows = not (all(op.get("action") == "remove" for op in ops)
                         or (len(ops) == 1 and working == entries))
            if grows and new_total > limit:
                if len(ops) == 1 and ops[0].get("action") == "add":  # the advertised single add
                    return self._add_overflow(target, content, limit)
                return self._batch_failure(target, _oversized_entry_message(target, entries, working, limit) or (
                    f"Applying all {len(operations)} operations {_over_limit(new_total, limit)} more. Add "
                    f"removes or shortening patches of other stale entries to the same batch, then retry."),
                    "over_budget")
            if not commit:
                return _separator_error(working) or {"success": True, "matched_entries": matched}
            # op index -> full entry text its replace/remove selected (#117952), 1-based to
            # match the "Operation N" error numbering the model sees for failed ops.
            replaced, removed, patched = {}, {}, {}
            for i, (op, previous_content) in enumerate(zip(ops, matched), 1):
                if previous_content is not None:
                    result_map = {"replace": replaced, "patch": patched, "remove": removed}.get(op.get("action"))
                    if result_map is not None:
                        result_map[i] = previous_content
            replaced_fields: dict[str, Any] = {"replaced_entries": replaced} if replaced else {}
            if unchanged:
                replaced_fields["unchanged_operations"] = unchanged
            if patched:
                replaced_fields["patched_entries"] = patched
                replaced_fields["patched_entries_after"] = produced
            if removed:
                replaced_fields["removed_entries"] = removed
            return working, f"Applied {len(operations)} operation(s).", replaced_fields
        return self._mutate(target, _apply, skip_drift=not commit, dropped=dropped)

    def format_for_system_prompt(self, target: str) -> Optional[str]:
        """Frozen load-time snapshot (NOT live state — mid-session writes don't touch
        it, preserving the prefix cache); None if empty."""
        return self._system_prompt_snapshot.get(target, "") or None

    def _success_response(self, target: str, message: str | None = None, **extra) -> dict[str, Any]:
        """TERMINAL and WITHOUT the entries list: echoing entries invites the model to
        "find more to fix" and re-issue the same ops. A successful write resets the
        per-turn failure budget. ``**extra`` mirrors ``_error``'s convention — e.g. the
        full text a replace overwrote (#117952), deliberately visible despite the
        no-entries rule: silent data loss is the failure this field exists to prevent."""
        # A successful write means the consolidation loop made progress, so the per-turn failure budget
        # resets (the cap counts consecutive failures, not lifetime ones within a turn) (#42405).
        self._consolidation_failures = 0
        return {"success": True, "done": True, "target": target,
                "usage": self._usage_pct(target, self._char_count(target)),
                "entry_count": len(self._entries_for(target)), **({"message": message} if message else {}),
                **extra,
                "note": "Write saved. This update is complete — do not repeat it."}

    def _render_block(self, target: str, entries: list[str]) -> str:
        """System prompt block: header + usage indicator + entries ("" when empty)."""
        if not entries:
            return ""
        content, sep = ENTRY_DELIMITER.join(entries), "═" * 46
        title = MEMORY_BLOCK_HEADERS["user" if target == "user" else "memory"]
        return f"{sep}\n{title} [{self._usage_pct(target, len(content))}]\n{sep}\n{content}"

    @staticmethod
    def _read_raw_checked(path: Path) -> tuple[str, bool]:
        """``(raw, read_ok)``; ``read_ok`` is False ONLY when the file EXISTS but can't be
        read. Decoding stays STRICT (``errors="replace"`` would hand callers a lossy view
        a save then persists); ``utf-8-sig`` strips a Notepad BOM off the first entry."""
        if not path.exists():
            return "", True
        try:
            # utf-8-sig strips a leading UTF-8 BOM (Notepad-edited memory files on Windows) and is
            # byte-identical to utf-8 otherwise. Plain utf-8 kept U+FEFF glued to the first entry,
            # corrupting matching/dedup for that entry forever (#10878 / PR #10888). Decode errors stay
            # STRICT on purpose: errors="replace" would hand read-modify-write callers a lossy view that a
            # subsequent save persists over the real bytes — the wipe class documented above. Undecodable
            # bytes must surface as read_ok=False.
            return path.read_text(encoding="utf-8-sig"), True
        except (OSError, UnicodeDecodeError):
            return "", False

    @staticmethod
    def _parse_entries(raw: str) -> list[str]:
        """Stripped, non-empty entries; splits on the FULL delimiter so a bare "§" survives."""
        return [e for e in (x.strip() for x in raw.split(ENTRY_DELIMITER)) if e]

    @staticmethod
    def _read_file(path: Path) -> list[str]:
        """Entries of a memory file ([] on any error). Read-only callers only; mutation
        paths use ``_read_raw_checked`` so they can refuse to overwrite an unreadable file."""
        return MemoryStore._parse_entries(MemoryStore._read_raw_checked(path)[0])

    @staticmethod
    def _write_file(path: Path, entries: list[str], before_replace=None):
        """Atomic temp-file + rename: readers never see a truncated file. Callers
        hold ``_file_lock`` (via ``_mutate``): a bare write from an earlier snapshot
        drops concurrent entries (#119668)."""
        try:
            atomic_write_text(path, ENTRY_DELIMITER.join(entries), tmp_prefix=".mem_", before_replace=before_replace)
        except OSError as e:
            raise RuntimeError(f"Failed to write memory file {path}: {e}")

    def _has_oversized_entry(self, target: str, raw: str) -> bool:
        """True when one entry in *raw* is longer than the whole-file limit. A tool write
        never produces one, so it is free-form text appended without delimiters, or an entry
        written before the limit was lowered. Layout differences (blank lines around ``§``,
        empty entries, padding) are NOT drift: parsing only strips whitespace, so the flush
        loses nothing but whitespace, and refusing there blocked every replace/remove on a
        hand-formatted file for good (#107270)."""
        return max(map(len, self._parse_entries(raw)), default=0) > self._char_limit(target)

    def _drift_backup(self, target: str, raw: str) -> str:
        """``.bak.<ts>[.<n>]`` snapshot of *raw* before a drift refusal or a delete that drops an
        oversized entry. Created exclusively: two snapshots in the same second never overwrite
        each other, since a later delete's snapshot no longer holds what an earlier one removed."""
        path = self._path_for(target)
        stem = path.suffix + f".bak.{int(time.time())}"
        n = 0
        while True:
            bak_path = path.with_suffix(stem + (f".{n}" if n else ""))
            try:
                with open(bak_path, "x", encoding="utf-8") as fh:
                    fh.write(raw)
                return str(bak_path)
            except FileExistsError:
                n += 1
            except OSError:
                return str(bak_path) + _BACKUP_FAILED
