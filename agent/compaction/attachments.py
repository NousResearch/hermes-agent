"""Keep recoverable @file previews within the compaction trigger (#178759)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent.compaction.assembly import _COMPACTION_TAIL_MARKER
from agent.compaction.stubs import signed_replay_span
from agent.context_references import ContextReference, parse_context_references
from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough
from session_rules.turns import _strip_context_summary_handoff_message, drop_stale_api_content

_FOOTER = "\n\n--- Attached Context ---\n\n"
_NEXT_FILE = re.compile(r"\n\n(?=📄 @file:|📎 @file:)")
_HEADER = re.compile(r"📄 (@file:[^\n]+) \(([0-9]{1,10}) tokens\)\n```[a-z]*\n")


@dataclass(frozen=True)
class _Preview:
    row: int
    start: int
    end: int
    ref: str
    body: str
    tokens: int

    def snapshot(self, session_id: str) -> tuple[str, str] | None:
        """Never re-open a path from history. The source may have moved, changed or disappeared."""
        from tools.results import write_pruned_original

        try:
            saved = write_pruned_original(self.body, session_id or "session", "attachment", self.ref)
        except (OSError, StopIteration):  # unavailable cache or exhausted archive names
            return None
        if saved is None:
            return None
        pointer = (f"📎 {self.ref} ({self.tokens} tokens) — archived preview. "
                   f"Read line ranges with offset and limit using read_file on {saved[1]}")
        return saved[0], pointer


def _preview(row: int, start: int, ref: str, block: str) -> _Preview | None:
    header = _HEADER.match(block)
    if not header or header[1] != ref or not block.endswith("\n```"):
        return None
    body = block[header.end():-4]
    if estimate_tokens_rough(body) != int(header[2]):
        return None
    return _Preview(row, start, start + len(block), ref, body, int(header[2]))


def fit_new_file_blocks(blocks: list[str], refs: list[ContextReference], excess: int) -> bool:
    """Replace only known text expansions. A failed snapshot must not silently submit a partial turn."""
    from tools.results import discard_archives

    files = [preview for i, (ref, block) in enumerate(zip(refs, blocks))
             if ref.kind == "file" and (preview := _preview(i, 0, ref.raw, block))]
    written = []
    for file in sorted(files, key=lambda f: -f.tokens):
        saved = file.snapshot("inbound")
        if saved is None:
            discard_archives(written)
            return False
        path, pointer = saved
        saved_tokens = estimate_tokens_rough(blocks[file.row]) - estimate_tokens_rough(pointer)
        if saved_tokens <= 0:
            discard_archives([path])
            continue
        written.append(path)
        blocks[file.row] = pointer
        excess -= saved_tokens
        if excess <= 0:
            break
    return True


def _previews(index: int, row: dict[str, Any]) -> list[_Preview]:
    """Recover only complete, matching file footers, never a quoted header or trailing user text."""
    content = row.get("content")
    if row.get("role") != "user" or not isinstance(content, str) or _FOOTER not in content:
        return []
    # An older compaction may have placed a handoff before or after the actual request.
    live = _strip_context_summary_handoff_message(row)
    text = live and live.get("content")
    if not isinstance(text, str) or text.count(_FOOTER) != 1:
        return []
    prompt, _, footer = text.partition(_FOOTER)
    refs = [ref.raw for ref in parse_context_references(prompt, plugins=False) if ref.kind == "file"]
    blocks = _NEXT_FILE.split(footer)
    if not refs or len(blocks) != len(refs) or content.count(text) != 1:
        return []
    replay = row.get("api_content")
    if isinstance(replay, str) and replay.count(content) != 1:
        return []  # no unambiguous substitution in the provider's copy
    offset = content.index(text) + len(prompt) + len(_FOOTER)
    previews = []
    for ref, block in zip(refs, blocks):
        start = offset
        offset += len(block) + 2
        if block.startswith(f"📎 {ref} (") and "\n" not in block:
            continue
        file = _preview(index, start, ref, block)
        if file is None:
            return []
        previews.append(file)
    return previews


def _rewrite(rows: list[dict[str, Any]], changes: dict[int, list[tuple[int, int, str]]]) -> None:
    for index, replacements in changes.items():
        row = rows[index] = dict(rows[index])
        old = text = row["content"]
        for start, end, pointer in sorted(replacements, reverse=True):
            text = text[:start] + pointer + text[end:]
        row["content"] = text
        replay = row.get("api_content")
        drop_stale_api_content(row)
        if isinstance(replay, str):
            # compose_user_api_content can append memory or plugin text. Preserve it verbatim.
            row["api_content"] = replay.replace(old, text, 1)


def file_message_budget(messages: list[dict[str, Any]], threshold: int, current_tokens: int | None) -> int | None:
    """Carry request overhead (system, tools and any provider delta) across a history rewrite."""
    if not threshold or not any(isinstance(m.get("content"), str) and _FOOTER in m["content"] for m in messages):
        return None
    measured = estimate_messages_tokens_rough(messages)
    return threshold - max(0, (current_tokens or 0) - measured)


def offload_file_previews(
    messages: list[dict[str, Any]], budget: int | None, session_id: str, *, can_summarize: bool = False,
    retain_all: bool = False,
) -> list[dict[str, Any]] | None:
    """Give normal history compaction the first chance unless the previews alone exhaust the budget."""
    if budget is None or (pressure := estimate_messages_tokens_rough(messages)) < budget:
        return None
    frozen = signed_replay_span(messages)
    previews = [file for i, row in enumerate(messages) if i not in frozen for file in _previews(i, row)]
    if not previews or (can_summarize and sum(f.tokens for f in previews) < budget):
        return None
    from tools.results import discard_archives

    latest = max(i for i, row in enumerate(messages) if row.get("role") == "user")
    changes: dict[int, list[tuple[int, int, str]]] = {}
    # Preserve the newest ask when recovering an older attachment suffices. Stable ties prefer older rows.
    for file in sorted(previews, key=lambda f: (f.row == latest, -f.tokens)):
        saved = file.snapshot(session_id)
        if saved is None:
            continue
        path, pointer = saved
        block = messages[file.row]["content"][file.start:file.end]
        savings = estimate_tokens_rough(block) - estimate_tokens_rough(pointer)
        if savings <= 0:
            discard_archives([path])
            continue
        changes.setdefault(file.row, []).append((file.start, file.end, pointer))
        pressure -= savings
        if pressure < budget:
            break
    if not changes:
        return None
    result = [{**row, _COMPACTION_TAIL_MARKER: True} if retain_all else dict(row) for row in messages]
    _rewrite(result, changes)
    return result


def archive_summary_files(rows: list[dict[str, Any]], start: int, end: int, session_id: str,
                          telemetry: dict[str, Any]) -> bool:
    """After summarization, give the existing archive list a pointer for each replaced preview."""
    from tools.results import discard_archives

    changes: dict[int, list[tuple[int, int, str]]] = {}
    written = []
    for i in range(start, end):
        for file in _previews(i, rows[i]):
            saved = file.snapshot(session_id)
            if saved is None:
                discard_archives(written)
                return False
            path, pointer = saved
            written.append(path)
            changes.setdefault(i, []).append((file.start, file.end, pointer))
    if changes:
        _rewrite(rows, changes)
        telemetry["file_previews_archived"] = True
    return True
