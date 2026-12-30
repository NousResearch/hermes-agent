"""Keep recoverable @file previews within the compaction trigger (#178759)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agent.compaction.assembly import _COMPACTION_TAIL_MARKER
from agent.compaction.stubs import signed_replay_span
from agent.context_references import (
    _GIT_REFERENCE_ARGS, _QUOTED_REFERENCE_VALUE, ContextReference, parse_context_references,
)
from agent.model_metadata import estimate_messages_tokens_rough, estimate_tokens_rough
from session_rules.turns import _strip_context_summary_handoff_message, drop_stale_api_content

if TYPE_CHECKING:
    from agent.compaction.context_compressor import ContextCompressor

_FOOTER = "\n\n--- Attached Context ---\n\n"
_NEXT_BLOCK = re.compile(r"\n\n(?=📄 @file:|📎 @|📁 @folder:|🌐 @url:|🧾 git |📌 @)")
_MEDIA_LINE = re.compile(rf"@image:(?:{_QUOTED_REFERENCE_VALUE}|\S+)|\[screenshot(?: detail=(?:low|high|auto))?\]")
_HEADER = re.compile(r"📄 (@file:[^\n]+) \(([0-9]{1,10}) tokens\)\n```[a-z]*\n")


@dataclass(frozen=True)
class _Preview:
    row: int
    start: int
    end: int
    ref: str
    body: str
    tokens: int
    part: int | None = None

    def snapshot(self, session_id: str) -> tuple[str, str] | None:
        """Never re-open a path from history. The source may have moved, changed or disappeared."""
        from tools.results import write_pruned_original

        try:
            saved = write_pruned_original(self.body, session_id or "session", "attachment", self.ref)
        except (OSError, StopIteration):  # unavailable cache or exhausted archive names
            return None
        if saved is None:
            return None
        pointer = (f"📎 {self.ref} ({self.tokens} tokens) — attached text, saved. "
                   f"Read line ranges with offset and limit using read_file on {saved[1]}")
        return saved[0], pointer


def _preview(row: int, start: int, ref: str, block: str, part: int | None = None) -> _Preview | None:
    header = _HEADER.match(block)
    if not header or header[1] != ref or not block.endswith("\n```"):
        return None
    body = block[header.end():-4]
    if estimate_tokens_rough(body) != int(header[2]):
        return None
    return _Preview(row, start, start + len(block), ref, body, int(header[2]), part)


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


def _footer_parts(content: Any) -> list[tuple[int | None, str]]:
    """Keep the location of a native text part. Media and separate plugin notes are opaque."""
    if isinstance(content, str):
        return [(None, content)] if _FOOTER in content else []
    if not isinstance(content, list):
        return []
    return [(i, p["text"]) for i, p in enumerate(content)
            if isinstance(p, dict) and p.get("type") == "text"
            and isinstance(p.get("text"), str) and _FOOTER in p["text"]]


def _without_media_lines(footer: str) -> str:
    """The TUI appends @image directives. The text-only session projection adds screenshot markers."""
    end = len(footer)
    while (start := footer.rfind("\n", 0, end)) >= 0 and _MEDIA_LINE.fullmatch(footer, start + 1, end):
        end = start
    return footer[:end]


def _matches_other_block(ref: ContextReference, block: str) -> bool:
    """Check producer order, label and size without ever expanding a reference from history."""
    header, _, body = block.partition("\n")
    if ref.kind in _GIT_REFERENCE_ARGS:
        if not body.startswith("```diff\n") or not body.endswith("\n```"):
            return False
        body = body[len("```diff\n"):-4]
        try:
            label = "🧾 git " + " ".join(_GIT_REFERENCE_ARGS[ref.kind](ref))
        except ValueError:  # malformed @git: count in a stored prompt
            return False
    elif ref.kind in ("folder", "url"):
        label = ("📁 " if ref.kind == "folder" else "🌐 ") + ref.raw
    else:
        return False
    return header == f"{label} ({estimate_tokens_rough(body)} tokens)"


def _previews(index: int, row: dict[str, Any]) -> list[_Preview] | None:
    """The row's inline file previews; None when the row cannot be split into the blocks it was built from."""
    if row.get("role") != "user" or not (original := _footer_parts(row.get("content"))):
        return []
    # A handoff can sit before or after the request, even in a separate text part.
    live = _strip_context_summary_handoff_message(row)
    parts = _footer_parts(live.get("content")) if live else []
    if not any("📄 @file:" in text.partition(_FOOTER)[2] for _, text in parts):
        return []
    if len(original) != 1 or len(parts) != 1:
        return None
    part, content = original[0]
    _, text = parts[0]
    prompt, _, footer = text.partition(_FOOTER)
    refs = parse_context_references(prompt, plugins=False)
    if not any(ref.kind == "file" for ref in refs):
        return []
    if text.count(_FOOTER) != 1 or content.count(text) != 1:
        return None
    replay = row.get("api_content")
    if isinstance(replay, str) and replay.count(content) != 1:
        return None
    offset = content.index(text) + len(prompt) + len(_FOOTER)
    return _file_blocks(index, part, offset, refs, _without_media_lines(footer))


def _file_blocks(index: int, part: int | None, offset: int, refs: list[ContextReference],
                 footer: str) -> list[_Preview] | None:
    blocks = _NEXT_BLOCK.split(footer)
    if len(blocks) != len(refs):
        return None
    previews = []
    for ref, block in zip(refs, blocks):
        start = offset
        offset += len(block) + 2
        if "\n" not in block and block.startswith((f"📎 {ref.raw} (", f"📎 {ref.raw} — ")):
            continue
        if ref.kind != "file":
            if not _matches_other_block(ref, block):
                return None
            continue
        file = _preview(index, start, ref.raw, block, part)
        if file is None:
            return None
        previews.append(file)
    return previews


_Changes = dict[tuple[int, int | None], list[tuple[int, int, str]]]


def _rewrite(rows: list[dict[str, Any]], changes: _Changes) -> None:
    for (index, part), replacements in changes.items():
        row = rows[index] = dict(rows[index])
        content = row["content"]
        old = text = content if part is None else content[part]["text"]
        for start, end, pointer in sorted(replacements, reverse=True):
            text = text[:start] + pointer + text[end:]
        if part is None:
            row["content"] = text
        else:
            row["content"] = list(content)
            row["content"][part] = {**content[part], "text": text}
        replay = row.get("api_content")
        drop_stale_api_content(row)
        if isinstance(replay, str):
            # Keep provider-only notes and the media projection around the replaced text.
            row["api_content"] = replay.replace(old, text, 1)


def file_message_budget(messages: list[dict[str, Any]], threshold: int, current_tokens: int | None) -> int | None:
    """Carry request overhead (system, tools and any provider delta) across a history rewrite."""
    if not threshold or not any(m.get("role") == "user" and _footer_parts(m.get("content")) for m in messages):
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
    previews = [file for i, row in enumerate(messages) if i not in frozen for file in (_previews(i, row) or [])]
    if not previews or (can_summarize and sum(f.tokens for f in previews) < budget):
        return None
    from tools.results import discard_archives

    latest = max(i for i, row in enumerate(messages) if row.get("role") == "user")
    changes: _Changes = {}
    # Preserve the newest ask when recovering an older attachment suffices. Stable ties prefer older rows.
    for file in sorted(previews, key=lambda f: (f.row == latest, -f.tokens)):
        saved = file.snapshot(session_id)
        if saved is None:
            continue
        path, pointer = saved
        content = messages[file.row]["content"]
        text = content if file.part is None else content[file.part]["text"]
        block = text[file.start:file.end]
        savings = estimate_tokens_rough(block) - estimate_tokens_rough(pointer)
        if savings <= 0:
            discard_archives([path])
            continue
        changes.setdefault((file.row, file.part), []).append((file.start, file.end, pointer))
        pressure -= savings
        if pressure < budget:
            break
    if not changes:
        return None
    result = [{**row, _COMPACTION_TAIL_MARKER: True} if retain_all else dict(row) for row in messages]
    _rewrite(result, changes)
    return result


def offload_only(compressor: ContextCompressor, messages: list[dict[str, Any]], budget: int | None, n_messages: int, *,
                 can_summarize: bool = False) -> list[dict[str, Any]] | None:
    """The whole pass when moving previews out is enough, else None. Even an empty summary cannot shrink an oversized
    user turn, so this keeps every row."""
    projected = offload_file_previews(
        messages, budget, compressor._session_id, can_summarize=can_summarize, retain_all=True)
    if not projected:
        return None
    compressor.compression_count += 1
    result = compressor._finish_rewrite(projected, messages, n_messages, 0, offloaded=True)
    if compressor._active_compression_telemetry is not None:
        compressor._active_compression_telemetry.update(method="file_offload", file_previews_archived=True)
    return result


def shed_retained_previews(compressor: ContextCompressor, rows: list[dict[str, Any]],
                           budget: int | None) -> list[dict[str, Any]]:
    """Only shed retained previews when ordinary compaction did not reclaim enough space."""
    projected = offload_file_previews(rows, budget, compressor._session_id)
    if projected and compressor._active_compression_telemetry is not None:
        compressor._active_compression_telemetry["file_previews_archived"] = True
    return projected or rows


def warn_previews_archived(agent: Any, *, compacted: bool) -> None:
    """Tell the user once per compaction that attached text moved to a saved copy."""
    from agent.compaction.ui.telemetry import CompressionTelemetryMixin

    compressor = agent.context_compressor
    if (compacted and isinstance(compressor, CompressionTelemetryMixin)
            and (compressor._active_compression_telemetry or {}).get("file_previews_archived")):
        agent._emit_warning("The text of large @file attachments was saved during compression. The agent can use read_file "
                            "on the saved text, or you can reattach the files with @file.")


def archive_summary_files(rows: list[dict[str, Any]], start: int, end: int, session_id: str,
                          telemetry: dict[str, Any], *, budget: int | None) -> None:
    """After summarization, give the existing archive list a pointer for each replaced preview.

    A preview that cannot be read back or saved is summarized like any other text: refusing the compaction
    would refuse it on every later pass too, and block the chat for good."""
    if budget is None:  # no attachment in this chat
        return
    changes: _Changes = {}
    frozen = signed_replay_span(rows)
    for i in range(start, end):
        for file in (_previews(i, rows[i]) or []) if i not in frozen else []:
            if saved := file.snapshot(session_id):
                changes.setdefault((i, file.part), []).append((file.start, file.end, saved[1]))
    if changes:
        _rewrite(rows, changes)
        telemetry["file_previews_archived"] = True
