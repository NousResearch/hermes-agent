"""OpenAI-style -> Anthropic Messages API request conversion: model-id normalization, tool
schemas, and the message list (content blocks, thinking blocks and their signatures,
tool_use/tool_result pairing, cache_control placement, screenshot eviction, blank-block
scrubbing). Endpoint predicates come from ``agent/anthropic_endpoints.py`` so this module never
imports the adapter (no cycle)."""

import copy
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from agent.image_eviction_policy import images_all_within_many_image_limit, outbound_image_retire_count
from agent.anthropic_endpoints import _is_nous_portal_endpoint
from agent.anthropic_thinking_policy import anthropic_thinking_route, route_replays_prior_thinking
from session_rules.replay_blocks import without_closed_summary_reasoning

_SIGNED_ROUTES = ("native", "minimax")  # routes that verify thinking signatures (anthropic_thinking_route)

logger = logging.getLogger(__name__)

_THINKING_TYPES = frozenset(("thinking", "redacted_thinking"))
_CACHEABLE_TYPES = frozenset(("text", "tool_use"))
_EMPTY_TEXT_PLACEHOLDER = "(empty)"
_EMPTY_SCHEMA = {"type": "object", "properties": {}}
_BEDROCK_REGION_PREFIXES = ("global.", "us.", "eu.", "apac.", "ap.", "au.", "jp.", "ca.", "sa.", "me.", "af.")


def _block_type(b: Any) -> Any:
    """``type`` of a dict block, None for non-dicts."""
    return b.get("type") if isinstance(b, dict) else None


def _has_block_type(blocks: list[Any], types) -> bool:
    return any(_block_type(b) in types for b in blocks)


def _is_blank_text_block(b: Any) -> bool:
    """A text block whose ``text`` is not a non-whitespace string (None/int/blank all count) —
    Anthropic 400s on them ("text content blocks must contain non-whitespace text")."""
    return _block_type(b) == "text" and not (isinstance(b.get("text"), str) and b["text"].strip())


def _cache_control_of(b: Any) -> Optional[dict[str, Any]]:
    cc = b.get("cache_control") if isinstance(b, dict) else None
    return cc if isinstance(cc, dict) else None


def _text_block(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def _text_block_with_citations(text: Any, cits: Any) -> dict[str, Any]:
    """Text block carrying ``citations`` only when it is a non-empty list (the only input-valid shape)."""
    block: dict[str, Any] = _text_block(text)
    if isinstance(cits, list) and cits:
        block["citations"] = cits
    return block


def _parse_tool_args(raw: Any) -> Any:
    """JSON-decode a tool_call ``arguments`` string; non-strings pass through, bad JSON -> {}."""
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, ValueError):
        return {}


def _strip_thinking(blocks: list[Any]) -> list[Any]:
    return [b for b in blocks if _block_type(b) not in _THINKING_TYPES]


def _block_ids(blocks: list[Any], btype: str, key: str) -> set:
    return {b.get(key) for b in blocks if _block_type(b) == btype}


def _assistant_block_lists(result: list[dict[str, Any]]):
    """``(index, message)`` for every assistant message whose content is a block list."""
    return ((i, m) for i, m in enumerate(result) if m.get("role") == "assistant" and isinstance(m.get("content"), list))


def _carry_cache_control(out: dict[str, Any], b: Any, *, copy: bool = False) -> dict[str, Any]:
    """Carry a dict-valued ``cache_control`` marker from ``b`` onto ``out`` (returned); ``copy``
    shallow-copies it so the caller's dict is never shared with the wire payload."""
    cc = _cache_control_of(b)
    if cc is not None:
        out["cache_control"] = dict(cc) if copy else cc
    return out


def _split_blank_text_blocks(blocks: list[Any]) -> tuple[list[Any], Any, list[int]]:
    """``(kept, relocated_cache_control, dropped_indexes)``: drop blank text blocks, remembering
    the cache_control of the last one dropped so the caller can relocate the breakpoint."""
    dropped = [i for i, blk in enumerate(blocks) if _is_blank_text_block(blk)]
    kept = [blk for i, blk in enumerate(blocks) if i not in dropped]
    relocated = [cc for i in dropped if (cc := _cache_control_of(blocks[i])) is not None]
    return kept, relocated[-1] if relocated else None, dropped


def _is_bedrock_model_id(model: str) -> bool:
    """Bedrock ids (``anthropic.claude-opus-4-7``, ``us.anthropic.claude-*``) use dots as namespace
    separators that must be preserved verbatim."""
    return model.lower().startswith(_BEDROCK_REGION_PREFIXES + ("anthropic.",))


def normalize_model_name(model: str, preserve_dots: bool = False) -> str:
    """Strip the ``anthropic/`` prefix (case-insensitive) and, unless ``preserve_dots`` (DashScope:
    ``qwen3.5-plus``), convert version dots to hyphens for Claude models only (``claude-opus-4.6``
    -> ``claude-opus-4-6``). Bedrock ids keep their namespace dots; non-Anthropic names
    (``gpt-5.4``) keep dots as part of their canonical form."""
    if model.lower().startswith("anthropic/"):
        model = model[len("anthropic/"):]
    if not preserve_dots and not _is_bedrock_model_id(model) and model.lower().startswith(("claude-", "anthropic/")):
        # Only convert dots to hyphens for Anthropic/Claude models. See issue #17171.
        model = model.replace(".", "-")
    return model


def wire_model_name(model: str, base_url: Optional[str], *, preserve_dots: bool) -> str:
    """The id a Messages request to ``base_url`` sends for ``model``."""
    # Nous Portal routes on its own catalog ids (``anthropic/claude-opus-4.8``); normalizing would
    # make the model unresolvable there (prefix AND dots kept).
    return model if _is_nous_portal_endpoint(base_url) else normalize_model_name(model, preserve_dots=preserve_dots)


def _sanitize_tool_id(tool_id: str) -> str:
    """Anthropic requires ids matching [a-zA-Z0-9_-]; replace the rest, never empty."""
    return (re.sub(r"[^a-zA-Z0-9_-]", "_", tool_id) if tool_id else "") or "tool_0"


def _tool_use_block(tool_id: Any, name: Any, tool_input: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": _sanitize_tool_id(tool_id), "name": name, "input": tool_input}


def _normalize_tool_input_schema(schema: Any) -> dict[str, Any]:
    """Normalize a tool schema for Anthropic's validator: collapse nullable unions (``anyOf:
    [{type: string}, {type: null}]`` from Pydantic/MCP optional fields) to the non-null branch —
    optionality is already expressed by ``required``; ``keep_nullable_hint=False`` because the
    OpenAPI ``nullable`` keyword is not recognized. Top-level oneOf/allOf/anyOf are rejected with a
    generic 400, so they are dropped in favour of a plain object."""
    from tools.schema_sanitizer import strip_nullable_unions

    normalized = strip_nullable_unions(schema, keep_nullable_hint=False) if schema else None
    if not isinstance(normalized, dict):
        return dict(_EMPTY_SCHEMA)
    banned = {"oneOf", "allOf", "anyOf"}
    if banned & normalized.keys():
        normalized = {k: v for k, v in normalized.items() if k not in banned}
        normalized.setdefault("type", "object")
    if normalized.get("type") == "object" and not isinstance(normalized.get("properties"), dict):
        normalized = {**normalized, "properties": {}}
    return normalized


def convert_tools_to_anthropic(tools: list[dict]) -> list[dict]:
    """Convert OpenAI tool definitions to Anthropic format. Duplicate names are dropped with a
    warning (Anthropic hard-400s on them); ``cache_control`` on the OpenAI tool dict is forwarded."""
    result = []
    seen_names: set = set()
    for t in tools or []:
        fn = t.get("function", {})
        name = fn.get("name", "")
        # Defensive dedup: Anthropic rejects requests with duplicate tool names. Upstream injection paths
        # already dedup, but this guard converts a hard API failure into a warning. See: #18478
        if name and name in seen_names:
            logger.warning("convert_tools_to_anthropic: duplicate tool name '%s' — dropping second occurrence", name)
            continue
        if name:
            seen_names.add(name)
        anthropic_tool: dict[str, Any] = {
            "name": name, "description": fn.get("description", ""),
            "input_schema": _normalize_tool_input_schema(fn.get("parameters") or {}),
        }
        result.append(_carry_cache_control(anthropic_tool, t, copy=True))
    return result


def _image_block_from_openai_url(url: str) -> dict[str, Any]:
    """OpenAI image URL / data URL -> Anthropic ``image`` block. The API checks ``media_type`` against
    the payload's magic bytes, so the bytes win over the label: a JPEG screenshot embedded under a
    caller's ``image/png`` hint 400s every replay once in history. So does an inline format the API
    rejects (svg+xml, bmp, tiff), by label or by bytes: an SVG is rasterized to PNG when a rasterizer
    is installed, anything else unsupported becomes a text placeholder."""
    from agent.image_routing import _sniff_mime_from_base64
    from tools.vision_tools_image_prep import (_ANTHROPIC_SUPPORTED_MEDIA_TYPES, rasterize_svg_data_url,
                                               unsupported_inline_image_media_type)
    url = str(url or "").strip()
    if not url.startswith("data:"):
        return {"type": "image", "source": {"type": "url", "url": url}}
    unsupported = unsupported_inline_image_media_type(url)
    if unsupported is None:  # the label alone is acceptable, so the request was refused only if the bytes disagree
        data = url.partition(",")[2]
        if (sniffed := _sniff_mime_from_base64(data)) in _ANTHROPIC_SUPPORTED_MEDIA_TYPES:
            return {"type": "image", "source": {"type": "base64", "media_type": sniffed, "data": data}}
        unsupported = sniffed
    if unsupported == "image/svg+xml" and (png_url := rasterize_svg_data_url(url)) is not None:
        url, unsupported = png_url, None
    if unsupported is not None:
        return _text_block(f"[image omitted: {unsupported} is not a supported image format]")
    header, _, data = url.partition(",")
    mime_part = header[len("data:"):].split(";", 1)[0].strip()
    media_type = mime_part if mime_part.startswith("image/") else "image/jpeg"
    media_type = "image/jpeg" if media_type.lower() == "image/jpg" else media_type
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


def _convert_content_part_to_anthropic(part: Any) -> Optional[dict[str, Any]]:
    """Convert one OpenAI-style content part to an Anthropic block (None -> dropped)."""
    if part is None:
        return None
    if not isinstance(part, dict):
        return _text_block(part if isinstance(part, str) else str(part))
    ptype = part.get("type")
    if ptype in ("input_text", "text"):
        # Rebuild from whitelisted fields only: stored SDK text blocks carry output-only siblings
        # (parsed_output, citations=None) that the INPUT schema rejects with 400.
        block = _text_block_with_citations(part.get("text", ""), part.get("citations") if ptype == "text" else None)
    elif ptype in {"image_url", "input_image"}:
        image_value = part.get("image_url", {})
        url = image_value.get("url", "") if isinstance(image_value, dict) else str(image_value or "")
        block = _image_block_from_openai_url(url)
    else:
        block = dict(part)
    if (cache_control := _cache_control_of(part)) is not None:
        block.setdefault("cache_control", dict(cache_control))
    return block


def _to_plain_data(value: Any, *, _depth: int = 0, _path: Optional[set] = None) -> Any:
    """Recursively convert SDK objects to plain Python data. ``_path`` tracks ids on the *current*
    recursion path (shared but non-cyclic objects convert normally while true cycles stringify);
    depth is capped at 20."""
    _path = set() if _path is None else _path
    obj_id = id(value)
    if _depth > 20 or obj_id in _path:
        return str(value)

    def rec(v):
        return _to_plain_data(v, _depth=_depth + 1, _path=_path)

    _path.add(obj_id)
    if hasattr(value, "model_dump"):
        try:
            # warnings=False: streaming-accumulator blocks trip pydantic's serializer-mismatch
            # UserWarning, which otherwise leaks to the terminal.
            dumped = value.model_dump(warnings=False)
        except TypeError:  # duck-typed model_dump without pydantic's signature
            dumped = value.model_dump()
        result = rec(dumped)
    elif isinstance(value, dict):
        result = {k: rec(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        result = [rec(v) for v in value]
    elif hasattr(value, "__dict__"):
        result = {k: rec(v) for k, v in vars(value).items() if not k.startswith("_")}
    else:
        result = value
    _path.discard(obj_id)
    return result


def _extract_preserved_thinking_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Deep-copied thinking/redacted_thinking blocks from ``reasoning_details``; none from a turn a non-Claude
    Bedrock Converse model stamped (a GPT -> Claude switch or fallback): Claude rejects another family's
    sealed blobs (``Invalid `data` in `redacted_thinking` block``), and no Anthropic route signed them."""
    raw_details = message.get("reasoning_details")
    if not isinstance(raw_details, list):
        return []
    from agent.bedrock_adapter import reasoning_minted_outside_claude

    if reasoning_minted_outside_claude(message):
        return []
    return [
        copy.deepcopy(d)
        for d in raw_details
        if isinstance(d, dict) and str(d.get("type", "") or "").strip().lower() in _THINKING_TYPES
    ]


def _convert_content_to_anthropic(content: Any) -> Any:
    """Convert an OpenAI multimodal content list to Anthropic blocks (non-lists pass through)."""
    if not isinstance(content, list):
        return content
    return [b for b in map(_convert_content_part_to_anthropic, content) if b is not None]


def _content_parts_to_anthropic_blocks(parts: Any) -> list[dict[str, Any]]:
    """Tool-message content parts -> tool_result inner blocks (text + image only, the types
    Anthropic accepts there). Used for multimodal tool results."""
    out: list[dict[str, Any]] = []
    for block in map(_convert_content_part_to_anthropic, parts if isinstance(parts, list) else []):
        if not block:
            continue
        btype, text_val, src = block.get("type"), block.get("text"), block.get("source")
        if btype == "text" and isinstance(text_val, str) and text_val:
            out.append(_text_block(text_val))
        elif btype == "image" and isinstance(src, dict) and src:
            out.append({"type": "image", "source": src})
    return out


def _safe_text(text: Any) -> str:
    """``text`` if non-whitespace, else the placeholder. A blank text block stored in history (e.g.
    by compression) is replayed on every turn and wedges the session with HTTP 400; the placeholder
    is self-healing. Mirrors ``bedrock_adapter._safe_text`` (kept separate on purpose)."""
    text = "" if text is None else str(text)
    return text if text.strip() else _EMPTY_TEXT_PLACEHOLDER


def _replay_text(b: dict[str, Any]) -> Optional[dict[str, Any]]:
    # Drop blank blocks rather than coerce in place: the caller relocates any cache_control and
    # falls back to a placeholder only when nothing survives, so "(empty)" never sits as
    # model-visible noise next to real blocks.
    if _is_blank_text_block(b):
        return None
    return _carry_cache_control(_text_block_with_citations(b["text"], b.get("citations")), b)


def _replay_thinking(b: dict[str, Any]) -> dict[str, Any]:
    out = {"type": "thinking", "thinking": b.get("thinking", "")}
    return {**out, "signature": b["signature"]} if b.get("signature") else out


def _replay_redacted_thinking(b: dict[str, Any]) -> Optional[dict[str, Any]]:
    return {"type": "redacted_thinking", "data": b["data"]} if b.get("data") else None


def _replay_tool_use(b: dict[str, Any]) -> dict[str, Any]:
    return _carry_cache_control(_tool_use_block(b.get("id", ""), b.get("name", ""), b.get("input", {})), b)


def _replay_image(b: dict[str, Any]) -> Optional[dict[str, Any]]:
    src = b.get("source")
    return {"type": "image", "source": src} if isinstance(src, dict) else None


_REPLAY_SANITIZERS = {
    "text": _replay_text, "thinking": _replay_thinking, "redacted_thinking": _replay_redacted_thinking,
    "tool_use": _replay_tool_use, "image": _replay_image,
}


def _sanitize_replay_block(b: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Whitelist a stored Anthropic block so it is valid as REQUEST input. SDK response blocks carry
    output-only fields the INPUT schema forbids ("Extra inputs are not permitted": ``parsed_output``,
    ``caller``, ``citations=None``), and ``_to_plain_data`` captured them verbatim. Whitelist per
    type (not blacklist) so future SDK fields can't reintroduce the bug; unknown types are dropped.
    Returns a clean block or None."""
    if not isinstance(b, dict):
        return None
    sanitizer = _REPLAY_SANITIZERS.get(b.get("type"))
    return sanitizer(b) if sanitizer else None


def _apply_assistant_cache_control_to_last_cacheable_block(blocks: list[dict[str, Any]], cache_control: Any) -> None:
    if not isinstance(cache_control, dict):
        return
    for block in reversed(blocks):
        if _block_type(block) in _CACHEABLE_TYPES:
            block.setdefault("cache_control", dict(cache_control))
            break


def _replay_ordered_blocks(m: dict[str, Any], ordered_blocks: list[Any]) -> Optional[list[dict[str, Any]]]:
    """Interleaved-thinking replay: rebuild the assistant turn from the verbatim block list
    normalize_response stored (only for turns interleaving SIGNED thinking with tool_use).
    Preserves block ORDER; returns None if nothing survives. tool_use ``input`` is re-sourced from
    ``tool_calls`` (redacted at storage time) rather than the captured block (raw API response, NOT
    redacted), so a secret the model inlined into a tool call never goes back on the wire."""
    redacted_input_by_id = {
        _sanitize_tool_id(tc.get("id", "")): _parse_tool_args((tc.get("function", {}) or {}).get("arguments", "{}"))
        for tc in m.get("tool_calls", []) or []
        if isinstance(tc, dict)
    }
    replayed: list[dict[str, Any]] = []
    relocated_cc = None
    dropped_blank_text = False
    for b in ordered_blocks:
        clean = _sanitize_replay_block(b)
        if clean is None:
            dropped_blank_text = dropped_blank_text or _block_type(b) == "text"
            if (cc := _cache_control_of(b)) is not None:  # relocate a dropped block's breakpoint
                relocated_cc = cc
            continue
        if clean.get("type") == "tool_use" and (redacted := redacted_input_by_id.get(clean.get("id", ""))) is not None:
            clean["input"] = redacted
        replayed.append(clean)
    # Nothing cacheable survived (e.g. signed thinking + blank text): emit the placeholder so the
    # turn stays schema-valid and a relocated marker has a carrier.
    if not _has_block_type(replayed, _CACHEABLE_TYPES) and (dropped_blank_text or relocated_cc is not None):
        replayed.append(_text_block(_EMPTY_TEXT_PLACEHOLDER))
    if not replayed:
        return None
    _apply_assistant_cache_control_to_last_cacheable_block(replayed, relocated_cc)
    _apply_assistant_cache_control_to_last_cacheable_block(replayed, m.get("cache_control"))
    # prompt_caching marks an assistant turn with text by writing cache_control INTO ``content``
    # (not top-level). This path never reads ``content``, so carry that marker over or the
    # breakpoint is burned rather than relocated.
    msg_content = m.get("content")
    if isinstance(msg_content, list):
        inline_cc = next((cc for cc in map(_cache_control_of, msg_content) if cc is not None), None)
        _apply_assistant_cache_control_to_last_cacheable_block(replayed, inline_cc)
    return replayed


def assistant_replay_carrier(m: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """``(ordered, blocks)``: the sanitized ordered sidecar when any block survives it (the whole turn
    then replays from it), else the ``reasoning_details`` thinking blocks. Single owner of carrier
    precedence for conversion, accounting and rejected-signature mirrors."""
    ordered_blocks = m.get("anthropic_content_blocks")
    if isinstance(ordered_blocks, list) and ordered_blocks:
        replayed = _replay_ordered_blocks(m, ordered_blocks)
        if replayed:
            return True, replayed
    return False, _extract_preserved_thinking_blocks(m)


def _interleaved_signature_layout_dead(message: dict[str, Any]) -> bool:
    """True when this turn's ``reasoning_details`` came from a block order the parallel-fields
    reconstruction cannot reproduce, so every signature on it is stale (#123923).

    The verbatim ``anthropic_content_blocks`` channel is in-memory only (schema migration 09
    dropped the column), so a turn restored from state.db replays through the parallel-fields
    fallback — which always hoists ALL thinking blocks ahead of the tool_use blocks they may
    have been signed after. Anthropic signs each block against the content preceding it, so an
    interleaved turn (>=2 signed thinking blocks + tool_calls) replays with a dead second
    signature and 400s "thinking blocks cannot be modified" on every resume of a
    heartbeat-spawned session.

    The ``>= 2`` threshold is the single-block boundary, and it is a trade-off, not
    an exact fingerprint: with exactly ONE signed block the parallel-fields signature order is
    only provably dead when the block did NOT sit first on the original wire
    (``tool_use -> thinking -> tool_use`` restores hoisted yet still signed).
    ``reasoning_details`` carries no position, so the two single-block shapes are
    indistinguishable after restore — treating both as dead would strip valid signatures
    from the ordinary ``thinking -> tool_use`` turn. And with interleaved thinking Anthropic
    does NOT guarantee the first thinking block precedes every tool_use (thinking is
    permitted between tool calls), so that residual single-block case stays live here. The
    stronger provenance-based policy (demote ANY restored signed thinking when the ordered
    channel is absent) is #124570.

    The same blindness cuts the other way and is accepted too: a turn that emitted ALL its
    signed thinking blocks BEFORE the tool blocks on the wire (``thinking, (redacted_)thinking,
    tool_use, tool_use`` — a shape the wire format permits) reconstructs byte-identically, so
    its signatures were still valid; this gate demotes it anyway. That is a continuity/cache
    cost (a resume drops a signature replay it could have kept), never a 400 — the failure the
    gate exists to prevent. ``reasoning_details`` order alone cannot distinguish "all thinking
    led" from "interleaved" because both persist as the same flat list; only ordered-block
    provenance (#124570) can.
    """
    if not (isinstance(message.get("tool_calls"), list) and message["tool_calls"]):
        return False
    raw_details = message.get("reasoning_details")
    if not isinstance(raw_details, list):
        return False
    signed_thinking = [
        d for d in raw_details
        if isinstance(d, dict) and str(d.get("type", "") or "").strip().lower() in _THINKING_TYPES
        and (d.get("signature") or d.get("data"))
    ]
    return len(signed_thinking) >= 2


def _convert_assistant_message(m: dict[str, Any]) -> dict[str, Any]:
    """Assistant message -> Anthropic content blocks (thinking, text, tool_use, Kimi/DeepSeek
    reasoning_content injection)."""
    # apply_anthropic_cache_control marks an assistant turn with non-empty text by writing cache_control
    # INTO ``content`` (see _apply_cache_marker's list branch), not at the top level. This branch rebuilds
    # the message from ordered_blocks and never reads ``content``, so that marker would be dropped -- and
    # because _can_carry_marker already counted this message as a carrier, the breakpoint is burned rather
    # than relocated. #56195 covered the complementary shape (blank content -> top-level marker); this is
    # the interleaved thinking + preamble-text + tool_use shape.
    content = m.get("content", "")
    ordered, blocks = assistant_replay_carrier(m)
    if ordered:
        return {"role": "assistant", "content": blocks}
    # Interleaved turn restored from state.db: the parallel-fields reconstruction hoists thinking
    # above the tool_use blocks the signatures were computed against, so every signature on it is
    # dead. Flag the CONVERTED message (never the caller's history dict) so
    # _manage_thinking_signatures demotes the blocks to text on the latest turn and strips them on
    # earlier turns, instead of replaying a guaranteed-400 layout (#123923).
    layout_dead = _interleaved_signature_layout_dead(m)
    # Blank text blocks are dropped; a cache marker riding on one is relocated onto the last
    # surviving cacheable block (prompt_caching sets cache_control on content[-1], which may be
    # exactly the blank block).
    relocated_cc = None
    if isinstance(content, list):
        kept, relocated_cc, _ = _split_blank_text_blocks(_convert_content_to_anthropic(content))
        blocks.extend(kept)
    elif content and str(content).strip():
        blocks.append(_text_block(str(content)))
    for tc in m.get("tool_calls", []):
        if not tc or not isinstance(tc, dict):
            continue
        fn = tc.get("function", {})
        blocks.append(_tool_use_block(tc.get("id", ""), fn.get("name", ""), _parse_tool_args(fn.get("arguments", "{}"))))
    # Kimi's /coding endpoint requires reasoning_content on replayed tool-call turns — even ""
    # (injected as a fallback upstream). Prepend, since thinking must precede text/tool_use. Skip
    # when reasoning_details already supplied (signed) thinking blocks: a duplicate unsigned one
    # would be downgraded to a spurious text block on the last assistant message.
    # See hermes-agent#13848. Accept empty string "" — _copy_reasoning_content_for_api() injects "" as a
    # tier-3 fallback for Kimi tool-call messages that had no reasoning.
    reasoning_content = m.get("reasoning_content")
    if isinstance(reasoning_content, str) and not _has_block_type(blocks, _THINKING_TYPES):
        blocks.insert(0, {"type": "thinking", "thinking": reasoning_content})
    # Empty assistant content is rejected. Fall back ONLY to the placeholder, never to raw
    # ``content`` — that is the unfiltered blank payload just removed. Markers are applied after
    # the fallback so one from a sole dropped blank block lands on the placeholder.
    effective = blocks or [_text_block(_EMPTY_TEXT_PLACEHOLDER)]
    _apply_assistant_cache_control_to_last_cacheable_block(effective, relocated_cc)
    _apply_assistant_cache_control_to_last_cacheable_block(effective, m.get("cache_control"))
    converted = {"role": "assistant", "content": effective}
    if layout_dead:
        converted["_thinking_signature_invalidated"] = True
    return converted


def _tool_result_content(m: dict[str, Any]) -> Any:
    """Resolve a tool message's content into tool_result content (blocks or string)."""
    content = m.get("content", "")
    multimodal_blocks: Optional[list[dict[str, Any]]] = None
    if isinstance(content, dict) and content.get("_multimodal"):
        multimodal_blocks = _content_parts_to_anthropic_blocks(content.get("content") or [])
        if not multimodal_blocks and content.get("text_summary"):
            multimodal_blocks = [_text_block(str(content["text_summary"]))]
    elif isinstance(content, list):
        converted = _content_parts_to_anthropic_blocks(content)
        # A rejected image leaves a placeholder; dumping the source parts instead resends its payload as text.
        if _has_block_type(converted, {"image"}) or _has_block_type(content, {"image_url", "input_image"}):
            multimodal_blocks = converted
    if multimodal_blocks is None:  # back-compat: blocks stashed under a private key
        stashed = m.get("_anthropic_content_blocks")
        if isinstance(stashed, list) and stashed:
            text_content = content if isinstance(content, str) and content.strip() else None
            multimodal_blocks = [_text_block(text_content)] + stashed if text_content else list(stashed)
    if multimodal_blocks:
        return multimodal_blocks
    return (content if isinstance(content, str) else json.dumps(content) if content else "") or "(no output)"


def _convert_tool_message_to_result(result: list[dict[str, Any]], m: dict[str, Any]) -> None:
    """Append a tool_result to ``result``, merging into a trailing tool_result user message when
    there is one. Mutates ``result`` in place."""
    tool_result = {
        "type": "tool_result", "tool_use_id": _sanitize_tool_id(m.get("tool_call_id", "")),
        "content": _tool_result_content(m),
    }
    _carry_cache_control(tool_result, m, copy=True)
    last = result[-1] if result else {}
    last_content = last.get("content") if last.get("role") == "user" else None
    if isinstance(last_content, list) and last_content and last_content[0].get("type") == "tool_result":
        last_content.append(tool_result)
    else:
        result.append({"role": "user", "content": [tool_result]})


def _convert_user_message(content: Any) -> dict[str, Any]:
    """Validate and convert a user message to Anthropic format."""
    if isinstance(content, list):
        content = _fix_blank_text_blocks_in_list(
            _convert_content_to_anthropic(content), placeholder_text="(empty message)",
            msg_index=-1, role="user", location="_convert_user_message",
        )
    elif not content or (isinstance(content, str) and not content.strip()):
        content = "(empty message)"
    return {"role": "user", "content": content}


def _strip_orphaned_tool_blocks(result: list[dict[str, Any]]) -> None:
    """Strip tool_use blocks with no matching tool_result, and vice versa. Compression/truncation
    can remove either side of a pair or insert messages between them. Anthropic requires the
    tool_result in the IMMEDIATELY FOLLOWING user message — a global id match is not enough.
    Mutates ``result`` in place."""
    # Pass 1: tool_use without an adjacent result.
    for i, m in _assistant_block_lists(result):
        tool_use_ids_in_turn = _block_ids(m["content"], "tool_use", "id")
        if not tool_use_ids_in_turn:
            continue
        adjacent_result_ids: set = set()
        if i + 1 < len(result):
            nxt = result[i + 1]
            if nxt.get("role") == "user" and isinstance(nxt.get("content"), list):
                adjacent_result_ids = _block_ids(nxt["content"], "tool_result", "tool_use_id")
        orphaned = tool_use_ids_in_turn - adjacent_result_ids
        if not orphaned:
            continue
        kept = [b for b in m["content"] if not (_block_type(b) == "tool_use" and b.get("id") in orphaned)]
        # A signed thinking block on this turn was signed against the ORIGINAL content and is now
        # dead (400 "thinking blocks in the latest assistant message cannot be modified"). Flag so
        # _manage_thinking_signatures demotes it.
        if len(kept) != len(m["content"]) and _has_block_type(m["content"], _THINKING_TYPES):
            m["_thinking_signature_invalidated"] = True
        m["content"] = kept if kept else [_text_block("(tool call removed)")]
    # Pass 2: tool_result whose tool_use no longer exists anywhere.
    surviving_tool_use_ids: set = set()
    for _, m in _assistant_block_lists(result):
        surviving_tool_use_ids |= _block_ids(m["content"], "tool_use", "id")
    for m in result:
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        new_content = [
            b for b in m["content"] if _block_type(b) != "tool_result" or b.get("tool_use_id") in surviving_tool_use_ids
        ]
        if len(new_content) != len(m["content"]):
            m["content"] = new_content if new_content else [_text_block("(tool result removed)")]


def _concat_content(prev: Any, curr: Any) -> list[Any]:
    """Merge two message contents into one block list, each side's blocks kept intact (a string
    becomes its own text block). Strings are never joined: the first turn's bytes must equal what a
    later request replays as a standalone turn, or the prompt-cache prefix diverges at that block
    (MoA appends per-turn guidance after ``user(task)`` on iteration 1 and replays ``user(task)``
    alone on iteration 2 — #112358)."""
    as_blocks = lambda c: [_text_block(c)] if isinstance(c, str) else list(c)
    return as_blocks(prev) + as_blocks(curr)


def _merge_consecutive_roles(result: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive same-role messages to enforce alternation. Returns a new list."""
    fixed: list[dict[str, Any]] = []
    for m in result:
        if not (fixed and fixed[-1]["role"] == m["role"]):
            fixed.append(m)
            continue
        if m["role"] != "user":
            # Keep the orphan-strip flag visible to _manage_thinking_signatures.
            if m.get("_thinking_signature_invalidated"):
                fixed[-1]["_thinking_signature_invalidated"] = True
            # The second message's thinking blocks were signed against a different turn boundary
            # and become invalid once merged.
            if isinstance(m["content"], list):
                m["content"] = _strip_thinking(m["content"])
        fixed[-1]["content"] = _concat_content(fixed[-1]["content"], m["content"])
    return fixed


def _keep_valid_thinking(content: list[Any], signature_dead: bool) -> list[Any]:
    """Keep valid signed Anthropic thinking, demoting readable unsigned/invalidated thinking.
    Preserved-thinking models apply this to historical turns too; older models apply it only
    to the latest assistant turn."""
    new_content = []
    for b in content:
        if _block_type(b) not in _THINKING_TYPES:
            new_content.append(b)
            continue
        is_redacted = b.get("type") == "redacted_thinking"
        signed = b.get("data") if is_redacted else b.get("signature")  # redacted 'data' IS the signature
        if signed and not signature_dead:
            new_content.append(b)
        elif (signature_dead or not is_redacted) and b.get("thinking"):
            new_content.append(_text_block(b["thinking"]))  # demote to plain text; dataless redacted dropped
    return new_content


def _current_tool_loop_start(result: list[dict[str, Any]]) -> int:
    """Index after the last user message carrying no tool result: every assistant turn from there on belongs
    to the in-flight tool loop, whose thinking Anthropic requires back. A steer merged into a tool_result
    turn still continues the loop."""
    for i in range(len(result) - 1, -1, -1):
        m = result[i]
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if not (isinstance(content, list) and any(_block_type(b) == "tool_result" for b in content)):
            return i + 1
    return 0


def _manage_thinking_signatures(result: list[dict[str, Any]], base_url: str | None, model: str | None) -> None:
    """Strip or preserve thinking blocks per endpoint. Mutates ``result`` in place.

    Anthropic signs thinking blocks against the full turn; any upstream mutation invalidates them
    (400 "Invalid signature in thinking block"). Signed routes (Anthropic, Nous Portal, Bedrock,
    Vertex, Foundry; MiniMax for its own blocks) keep valid signed blocks on every assistant turn
    when the model keeps prior thinking, else on every turn of the in-flight tool loop (the API
    requires those back and strips older turns itself; cutting at the latest assistant message
    broke the loop's earlier steps). Unknown relays cannot verify signatures and strip all; Kimi
    replays as-is; DeepSeek needs unsigned blocks round-tripped but rejects signed ones.
    """
    route = anthropic_thinking_route(base_url, model)
    # The latest assistant turn always keeps its thinking, even once a new user message closes its loop.
    loop_start = min(_current_tool_loop_start(result),
                     next((i for i in range(len(result) - 1, -1, -1) if result[i].get("role") == "assistant"), len(result)))
    preserve_prior = route_replays_prior_thinking(route, model)
    for idx, m in _assistant_block_lists(result):
        if route == "kimi":
            pass  # shared cleanup below still strips cache markers + the flag
        elif route == "deepseek":
            # Strip signed (or redacted-with-data), keep unsigned.
            new_content = [
                b for b in m["content"]
                if _block_type(b) not in _THINKING_TYPES or not (b.get("signature") or b.get("data"))
            ]
            m["content"] = new_content or [_text_block("(empty)")]
        elif route == "third_party" or (idx < loop_start and not preserve_prior):
            m["content"] = _strip_thinking(m["content"]) or [_text_block("(thinking elided)")]
        else:
            new_content = _keep_valid_thinking(m["content"], bool(m.get("_thinking_signature_invalidated")))
            m["content"] = new_content or [_text_block("(empty)")]
        # cache_control on thinking blocks interferes with signature validation.
        for b in m["content"]:
            if _block_type(b) in _THINKING_TYPES:
                b.pop("cache_control", None)
        m.pop("_thinking_signature_invalidated", None)  # internal flag, never on the wire


def _image_source_data(block: Any) -> Optional[str]:
    """Base64 payload of a wire ``image`` block, or None for a URL/native source (unmeasurable)."""
    source = block.get("source") if isinstance(block, dict) else None
    data = source.get("data") if isinstance(source, dict) else None
    return data if isinstance(data, str) else None


def _evict_old_screenshots(result: list[dict[str, Any]]) -> None:
    """Retire screenshot payloads once the request would cross the API's per-request image limit.

    Mutates ``result`` in place. The block ceiling is conditional on the request's actual image
    dimensions (the strict 20 only when some image exceeds the many-image per-side cap), so this
    pass reads the headers of the ``source.data`` payloads it already holds. It sizes the block
    budget AND the byte budget, the latter because the auxiliary Anthropic client
    (``agent.auxiliary_client`` via ``anthropic_adapter.build_anthropic_kwargs``) reaches this pass
    without the compressor's send-path pass, so it must hold the invariant alone -- previously with
    no request-size guard at all (post-#113953 review). Policy and rationale:
    :mod:`agent.image_eviction_policy`.
    """
    reserved = [
        (block, _image_source_data(block))
        for msg in result
        for block in (msg.get("content") if isinstance(msg.get("content"), list) else [])
        if _block_type(block) == "image"
    ]
    # Parallel tool calls land as sibling tool_result blocks inside ONE user message
    # (oldest first), so the inner walk must also run newest -> oldest or a batch that
    # ends mid-message retires the newest frames instead of the oldest (#103217).
    carriers = [
        (block, [(b, _image_source_data(b)) for b in block["content"] if _block_type(b) == "image"])
        for msg in reversed(result)
        for block in reversed(msg.get("content") if isinstance(msg.get("content"), list) else [])
        if _block_type(block) == "tool_result"
        and isinstance(block.get("content"), list)
        and _has_block_type(block["content"], {"image"})
    ]
    many_image_safe = images_all_within_many_image_limit(
        [
            *(data for _, data in reserved),
            *(data for _, images in carriers for _, data in images),
        ]
    )
    retire = outbound_image_retire_count(
        [len(images) for _, images in carriers],
        len(reserved),
        carrier_bytes_newest_first=[
            sum(len(data) for _, data in images if data) for _, images in carriers
        ],
        reserved_bytes=sum(len(data) for _, data in reserved if data),
        many_image_safe=many_image_safe,
    )
    for block, _ in carriers[len(carriers) - retire:]:
        placeholder = _text_block("[screenshot removed to save context]")
        block["content"] = [
            placeholder if _block_type(b) == "image" else b for b in block["content"]
        ]


def _ensure_leading_user_turn(result: list[dict[str, Any]]) -> None:
    """Anthropic requires messages[0].role == user; prepend a placeholder turn otherwise. A second
    auto-compaction can leave a role=assistant summary first, which the API rejects (often masked
    as a misleading tool_use/tool_result 400). The filler must be non-whitespace text or it trades
    that 400 for the blank-block one.

    The inserted text block must be non-whitespace: Anthropic separately rejects any text content block
    whose text is empty or whitespace-only ("text content blocks must contain non-whitespace text"), so a
    single space here traded the "leading assistant turn" 400 for that one (#69512 class). Uses the same
    placeholder as every other synthesized filler block in this module for consistency.
    """
    if result and result[0].get("role") != "user":
        result.insert(0, {"role": "user", "content": [_text_block(_EMPTY_TEXT_PLACEHOLDER)]})


def _fix_blank_text_blocks_in_list(
    blocks: list[Any], *, placeholder_text: str, msg_index: int, role: Any, location: str
) -> list[Any]:
    """Drop blank text blocks; relocate any cache_control they carried onto the last surviving
    cacheable block; if nothing survives, substitute one placeholder block (carrying the relocated
    marker). Non-text blocks and order are untouched. Returns a new list; logs structure only."""
    kept, relocated_cache_control, dropped = _split_blank_text_blocks(blocks)
    for block_index in dropped:
        logger.warning(
            "Pre-call sanitizer: dropped blank text content block "
            "(message_index=%d role=%s location=%s block_index=%d block_type=text)",
            msg_index, role, location, block_index,
        )
    kept = kept or [_text_block(placeholder_text)]
    _apply_assistant_cache_control_to_last_cacheable_block(kept, relocated_cache_control)
    return kept


def _scrub_blank_text_blocks(result: list[dict[str, Any]]) -> None:
    """Final boundary guard against blank text blocks (HTTP 400 "text content blocks must contain
    non-whitespace text"), including inside tool_result content. Runs LAST so a blank block from
    any current or future producer never reaches the wire. Mutates ``result`` in place."""
    for msg_index, msg in enumerate(result):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(content, list) or not content:
            continue
        msg["content"] = _fix_blank_text_blocks_in_list(
            content, placeholder_text=_EMPTY_TEXT_PLACEHOLDER if role == "assistant" else "(empty message)",
            msg_index=msg_index, role=role, location="content",
        )
        for blk in msg["content"]:
            inner = blk.get("content") if _block_type(blk) == "tool_result" else None
            if isinstance(inner, list) and inner:
                blk["content"] = _fix_blank_text_blocks_in_list(
                    inner, placeholder_text="(no output)", msg_index=msg_index, role=role, location="tool_result",
                )


def _convert_system_content(content: Any) -> Any:
    """System message content -> Anthropic ``system`` param (str, or block list when cache_control
    is present). With cache markers the blocks are copied (never mutating the caller's dicts) and
    blank text is replaced by the placeholder: Anthropic rejects blank system blocks too, and a
    blank block carrying a breakpoint can't simply be dropped."""
    if not isinstance(content, list):
        return content
    if not any(p.get("cache_control") for p in content if isinstance(p, dict)):
        return "\n".join(p["text"] for p in content if p.get("type") == "text")
    return [
        {**p, "text": _EMPTY_TEXT_PLACEHOLDER} if _is_blank_text_block(p) and isinstance(p.get("text"), str) else p
        for p in content
        if isinstance(p, dict)
    ]


def convert_messages_to_anthropic(
    messages: list[dict], base_url: str | None = None, model: str | None = None
) -> tuple[Optional[Any], list[dict]]:
    """Convert OpenAI-format messages to Anthropic format -> ``(system, messages)``. System is
    extracted into its own param (a string, or a block list when cache_control is present).
    ``base_url``/``model`` drive thinking-signature policy — unknown third-party relays strip
    signatures (they cannot verify them); Kimi-family endpoints/models keep unsigned
    reasoning_content-derived blocks, which Kimi requires even when empty. On signed routes a summary
    carrier whose tool loop has closed sends no thinking (``without_closed_summary_reasoning``)."""
    if anthropic_thinking_route(base_url, model) in _SIGNED_ROUTES:
        messages = without_closed_summary_reasoning(messages)
    system = None
    result: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            system = _convert_system_content(m.get("content", ""))
        elif role == "assistant":
            result.append(_convert_assistant_message(m))
        elif role == "tool":
            _convert_tool_message_to_result(result, m)
        else:
            result.append(_convert_user_message(m.get("content", "")))
    _strip_orphaned_tool_blocks(result)
    result = _merge_consecutive_roles(result)
    _ensure_leading_user_turn(result)
    _manage_thinking_signatures(result, base_url, model)
    _evict_old_screenshots(result)
    _scrub_blank_text_blocks(result)
    return system, result
