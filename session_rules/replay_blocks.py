"""Edit native provider replay blocks without reordering thinking or tool calls."""

from __future__ import annotations

from typing import Any, Optional


# Ordered provider replay sidecars the native converters send INSTEAD of ``content``:
# key -> (is a text block, build a text block, is a tool block).
ORDERED_REPLAY_SIDECARS = {
    "anthropic_content_blocks": (
        lambda b: b.get("type") == "text", lambda text: {"type": "text", "text": text},
        lambda b: b.get("type") == "tool_use",
    ),
    "bedrock_content_blocks": (
        lambda b: "text" in b, lambda text: {"text": text}, lambda b: "toolUse" in b,
    ),
}

# Reasoning an assistant row replays beside its text: parallel fields, and thinking blocks in the ordered sidecars.
_REASONING_REPLAY_KEYS = ("reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items")
_ORDERED_THINKING_BLOCKS = {
    "anthropic_content_blocks": lambda b: b.get("type") in ("thinking", "redacted_thinking"),
    "bedrock_content_blocks": lambda b: "reasoningContent" in b,
}


def drop_replayed_reasoning(msg: dict[str, Any]) -> None:
    """Drop the reasoning an assistant reply row would replay. Once compaction text joins the row, its signed
    thinking replays beside text it was not produced for, and the provider reads that pairing as reasoning
    extraction and refuses every later turn (#152513). A row with tool calls keeps its thinking: an in-flight
    tool loop must send it back, in order. Other roles carry none."""
    if msg.get("role") != "assistant" or msg.get("tool_calls"):
        return
    for key in _REASONING_REPLAY_KEYS:
        msg.pop(key, None)
    for key, is_thinking in _ORDERED_THINKING_BLOCKS.items():
        if isinstance(blocks := msg.get(key), list):
            msg[key] = [b for b in blocks if not (isinstance(b, dict) and is_thinking(b))]


def resync_ordered_sidecar(blocks: list[Any], text: str, spec: tuple) -> list[Any]:
    """*blocks* with every text block replaced by one block of *text*, at the first text block's
    slot (else before the first tool block). Thinking and tool blocks keep their order, so signed
    interleaved thinking still replays exactly."""
    is_text, make_text, is_tool = spec
    kept, slot = [], None
    for block in blocks:
        if isinstance(block, dict) and is_text(block):
            slot = len(kept) if slot is None else slot
            continue
        kept.append(block)
    if slot is None:
        slot = next((i for i, b in enumerate(kept) if isinstance(b, dict) and is_tool(b)), len(kept))
    if text:
        kept.insert(slot, make_text(text))
    return kept


def carry_into_ordered_sidecar(blocks: list[Any], prefix: str, suffix: str, spec: tuple) -> list[Any]:
    """*blocks* with *prefix* before the first text block and *suffix* after the last. A plain text
    block at that edge takes the text; any richer one (citations, cache markers) stays byte-identical
    beside a new block. No text block: one block before the first tool block."""
    is_text, make_text, is_tool = spec
    blocks, plain_keys = list(blocks), set(make_text(""))
    texts = [i for i, b in enumerate(blocks) if isinstance(b, dict) and is_text(b)]
    if not texts:
        slot = next((i for i, b in enumerate(blocks) if isinstance(b, dict) and is_tool(b)), len(blocks))
        return blocks[:slot] + [make_text(prefix + suffix)] + blocks[slot:] if prefix + suffix else blocks

    def plain(i: int) -> bool:
        return set(blocks[i]) <= plain_keys and isinstance(blocks[i].get("text"), str)

    if suffix:
        last = texts[-1]
        if plain(last):
            blocks[last] = make_text(blocks[last]["text"] + suffix)
        else:
            blocks.insert(last + 1, make_text(suffix))
    if prefix:
        first = texts[0]
        if plain(first):
            blocks[first] = make_text(prefix + blocks[first]["text"])
        else:
            blocks.insert(first, make_text(prefix))
    return blocks


def carry_into_codex_items(items: list[Any], prefix: str, suffix: str) -> Optional[list[Any]]:
    """*items* with *prefix* on the first assistant message's first text part and *suffix* on the
    last one's last; other items (commentary, phases) stay byte-identical. A changed item loses
    its ``id``, which names the bytes the model sent. ``None`` when no item can carry text."""
    def text_parts(item: Any) -> list[int]:
        if not (isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "assistant"):
            return []
        return [j for j, p in enumerate(item.get("content") or []) if isinstance(p, dict)
                and p.get("type") in ("output_text", "text") and isinstance(p.get("text"), str)]

    carriers = [i for i, item in enumerate(items) if text_parts(item)]
    if not carriers:
        return None
    out = list(items)
    for idx, text, at_start in ((carriers[0], prefix, True), (carriers[-1], suffix, False)):
        if not text:
            continue
        parts = list(out[idx]["content"])
        j = text_parts(out[idx])[0 if at_start else -1]
        parts[j] = {**parts[j], "text": text + parts[j]["text"] if at_start else parts[j]["text"] + text}
        out[idx] = {k: v for k, v in out[idx].items() if k != "id"} | {"content": parts}
    return out
