"""Keep GPT-Live assistant rows in the transcript and project their text for the model."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol


class _CarryReplayText(Protocol):
    def __call__(self, msg: dict[str, Any], *, prefix: str, suffix: str) -> None: ...


def is_voice_live_assistant(msg: Any) -> bool:
    metadata = msg.get("display_metadata") if isinstance(msg, dict) and msg.get("role") == "assistant" else None
    return isinstance(metadata, Mapping) and "voice_live" in metadata


def without_voice_live_rows(messages: list[dict]) -> list[dict]:
    """Set aside spoken assistant rows, keeping the original list when there are none."""
    ordinary = [msg for msg in messages if not is_voice_live_assistant(msg)]
    return ordinary if len(ordinary) != len(messages) else messages


def restore_voice_live_rows(original: list[dict], repaired: list[dict]) -> list[dict]:
    """Put spoken assistants back before the next surviving source dict (or at the end)."""
    positions = {id(msg): i for i, msg in enumerate(repaired)}
    voices: dict[int, list[dict]] = {}
    next_position = len(repaired)
    for msg in reversed(original):
        if is_voice_live_assistant(msg):
            voices.setdefault(next_position, []).append(msg)
        else:
            next_position = positions.get(id(msg), next_position)
    restored = []
    for i, msg in enumerate(repaired):
        restored.extend(reversed(voices.get(i, [])))
        restored.append(msg)
    restored.extend(reversed(voices.get(len(repaired), [])))
    return restored


def project_voice_live_for_model(
    source: list[dict],
    wire: list[dict],
    *,
    flatten_message_text: Callable[[Any], str],
    is_codex_interim: Callable[[dict], bool],
    carry_summary_into_replay_sidecars: _CarryReplayText,
) -> list[dict]:
    """Put spoken assistant text in the next plain assistant, without crossing a user turn.

    Wait through interims and complete tool runs. At a user boundary (or end),
    append to the preceding assistant if adjacent, otherwise use a new position
    after the results. An isolated interim can carry the text itself rather than
    adding an adjacent assistant. Leading speech before the first user goes into
    that user position as labeled context. Only the already-cloned wire is edited.
    """
    if not any(is_voice_live_assistant(msg) for msg in source):
        return wire

    projected: list[dict] = []
    pending: list[str] = []

    def attach(row: dict, *, prepend: bool = False) -> None:
        text = "\n".join(pending if row["role"] == "assistant" else (f"[GPT-Live assistant] {part}" for part in pending))
        content = row.get("content")
        if not isinstance(content, (str, list)):
            content = flatten_message_text(content)
        if prepend:
            prefix, suffix = (text + "\n" if content else text), ""
        else:
            prefix, suffix = "", ("\n" + text if content else text)
        if isinstance(content, list):
            part = {"type": "text", "text": text}
            row["content"] = [part, *content] if prepend else [*content, part]
        else:
            row["content"] = prefix + (content or "") + suffix
        carry_summary_into_replay_sidecars(row, prefix=prefix, suffix=suffix)
        pending.clear()

    def flush_pending() -> None:
        if projected and projected[-1].get("role") == "assistant":
            attach(projected[-1])
        else:
            new_row = {"role": "assistant"}
            attach(new_row)
            projected.append(new_row)

    for original, row in zip(source, wire, strict=True):
        role = row.get("role")
        if is_voice_live_assistant(original):
            if text := flatten_message_text(original.get("content")):
                pending.append(text)
            continue
        if pending:
            if role == "assistant" and not row.get("tool_calls") and not is_codex_interim(original):
                attach(row, prepend=True)
            elif role == "user":
                if projected:
                    flush_pending()
                else:
                    attach(row, prepend=True)
        projected.append(row)
    if pending:
        flush_pending()
    return projected
