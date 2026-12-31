"""Codex Responses API adapter: stateless format conversion and normalization for the
OpenAI Responses API (OpenAI Codex, xAI and other compatible endpoints; per-endpoint quirks come from the
provider profile that claims the endpoint, see :func:`responses_endpoint_quirks`)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import unicodedata
import uuid
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, TypeGuard

from agent.message_sanitization import coerce_tool_name
from agent.responses_namespaces import (
    NamespaceBindings, is_namespace_name, replay_namespace_identity, response_local_name, response_namespace_identity,
)
from agent.prompt_builder import DEFAULT_AGENT_IDENTITY
from agent.turn_tool_validation import fallback_call_id
from hermes_cli.route_identity import normalize_route_base_url
from session_rules.checkpoints import has_compaction_checkpoint, is_usable_checkpoint
from session_rules.turns import _SUMMARY_END_MARKER, is_compaction_summary_message

logger = logging.getLogger(__name__)


class ResponsesEndpointQuirks(NamedTuple):
    """Responses wire quirks of the endpoint, from the ``responses_*`` fields of the profile claiming it
    (``providers.profile_for_host``). Defaults are the generic wire."""
    replay_item_ids: bool = True
    prompt_cache_key: bool = True
    issuer_kind: str = ""
    native_compaction: bool = True
    profile_reasoning: bool = False


_GENERIC_ENDPOINT = ResponsesEndpointQuirks()


def responses_endpoint_quirks(base_url: Any) -> ResponsesEndpointQuirks:
    """Quirks for *base_url*; the generic wire when no registered profile claims it (or none is installed).
    Pure function of the URL and the registry, so every turn replays the same bytes for the same history."""
    from providers import profile_for_host

    profile = profile_for_host(str(base_url or ""))
    if profile is None:
        return _GENERIC_ENDPOINT
    return ResponsesEndpointQuirks(
        replay_item_ids=profile.responses_replay_item_ids, prompt_cache_key=profile.responses_prompt_cache_key,
        issuer_kind=profile.responses_issuer_kind, native_compaction=profile.responses_native_compaction,
        profile_reasoning=profile.responses_profile_reasoning,
    )


def drops_replay_item_ids(base_url: Any) -> bool:
    """Preflight flag: True when *base_url*'s endpoint binds replayed message-item ids to a connection."""
    return not responses_endpoint_quirks(base_url).replay_item_ids


def _classify_responses_issuer(
    *, is_xai_responses: bool = False, is_codex_backend: bool = False, base_url: Optional[str] = None,
    endpoint: Optional[ResponsesEndpointQuirks] = None,
) -> str:
    """Stable identifier for the endpoint that mints ``reasoning.encrypted_content``. Blobs are sealed to their
    issuer (HTTP 400 ``invalid_encrypted_content``), so stamping lets replay drop foreign blobs after a model switch.
    ``endpoint`` contributes the claiming profile's persisted ``responses_issuer_kind``."""
    endpoint_kind = endpoint.issuer_kind if endpoint is not None else ""
    for flag, kind in ((is_xai_responses, "xai_responses"), (bool(endpoint_kind), endpoint_kind), (is_codex_backend, "codex_backend")):
        if flag:
            return kind
    if not base_url:
        return "other"
    # The openai SDK appends a trailing slash to ``client.base_url`` and hosts are case-insensitive, so the
    # aux adapter and the main transport must canonicalise the same endpoint to one kind or aux calls drop
    # every main-minted blob.
    return f"other:{normalize_route_base_url(str(base_url).strip())}"


def _canonical_issuer_kind(kind: Any) -> Any:
    """Canonicalise a persisted ``other:<url>`` issuer stamp. Items stamped before canonicalisation carry the raw
    ``agent.base_url`` (trailing slash / host case) and must still replay on the same endpoint."""
    if isinstance(kind, str) and kind.startswith("other:"):
        return _classify_responses_issuer(base_url=kind[len("other:"):])
    return kind


# Per-process throttle for the cross-issuer skip warning.
_CROSS_ISSUER_WARN_EMITTED = False


def _wire_model_identity(model: Any) -> Optional[str]:
    """Canonical Responses wire model stamped on encrypted reasoning: blobs are sealed to the issuing
    model too, so a same-endpoint model switch must not replay them (HTTP 400)."""
    from agent.model_metadata import strip_codex_context_variant_suffix

    return str(strip_codex_context_variant_suffix(model or "")).strip() or None


# api.openai.com model families that accept ``reasoning.context: "all_turns"`` and honour a reasoning blob
# minted by a sibling variant of the same family (LIVE: gpt-5.4<->5.4-mini, 5.5->5.5-pro, 5.6-luna<->terra,
# 6-astra<->6.1-sol all rendered the blob). o-series, base gpt-5-mini/nano and gpt-5.1/5.2/5.3-codex 400 on
# all_turns, so they are deliberately absent; a blob from another family is silently left out (200), so those
# keep exact-model matching.
_OPENAI_ALL_TURNS_FAMILIES = ("gpt-5.4", "gpt-5.5", "gpt-5.6", "gpt-6")


def openai_reasoning_family(model: Any) -> Optional[str]:
    """``_OPENAI_ALL_TURNS_FAMILIES`` entry ``model`` belongs to (``gpt-6.1-sol`` -> ``gpt-6``), else None."""
    name = str(model or "").strip().lower()
    return next((f for f in _OPENAI_ALL_TURNS_FAMILIES if name == f or name.startswith((f + "-", f + "."))), None)


def _is_openai_api_issuer(issuer_kind: Any) -> bool:
    from utils import base_url_hostname

    return isinstance(issuer_kind, str) and issuer_kind.startswith("other:") and (
        base_url_hostname(issuer_kind[len("other:"):]).lower() == "api.openai.com"
    )


def _model_can_read_blob(issuer_kind: Optional[str], item_model: Any, current_model: Optional[str]) -> bool:
    """Exact model everywhere; same all_turns family on api.openai.com, which accepts sibling-variant blobs."""
    if current_model is None or item_model is None or item_model == current_model:
        return True
    family = openai_reasoning_family(current_model)
    return family is not None and family == openai_reasoning_family(item_model) and _is_openai_api_issuer(issuer_kind)


def strip_unverified_reasoning_items(
    messages: Any, *, issuer_kind: Optional[str], issuer_model: Optional[str],
) -> int:
    """First ``invalid_encrypted_content`` rung: drop the items the failing request REPLAYED without an exact
    issuer+model stamp (unstamped legacy blobs, sibling-variant blobs). Items another issuer or model minted
    were never sent (``_replay_reasoning_items`` skips them) and stay in history for a switch back.
    Consumes its own precondition (a second call removes nothing), so recovery cannot loop.
    Rebinds the filtered list, never mutates a shared one; returns the number of items removed."""
    def unverified_but_sent(item: Any) -> bool:
        if not isinstance(item, dict) or item.get("type") == "compaction" or item.get("type") in _TIMING_ITEM_TYPES:
            return False
        kind, model = _canonical_issuer_kind(item.get("_issuer_kind")), item.get("_issuer_model")
        if kind == issuer_kind and model == issuer_model:
            return False
        return (kind is None or kind == issuer_kind) and _model_can_read_blob(issuer_kind, model, issuer_model)

    removed = 0
    for msg in messages if isinstance(messages, list) else []:
        items = msg.get("codex_reasoning_items") if isinstance(msg, dict) and msg.get("role") == "assistant" else None
        if not isinstance(items, list) or not items:
            continue
        kept = [i for i in items if not unverified_but_sent(i)]
        removed += len(items) - len(kept)
        if kept:
            msg["codex_reasoning_items"] = kept
        else:
            msg.pop("codex_reasoning_items")
    return removed

# Codex/Harmony tool-call serialization leaked into assistant text (no structured function_call).
_TOOL_CALL_LEAK_PATTERN = re.compile(r"(?:^|[\s>|])to=functions\.[A-Za-z_][\w.]*", re.IGNORECASE)

# Codex-CLI-style shell call leaked as assistant text (``{"cmd": "..."}`` closing the message, scalar siblings only).
# Only classified as a leak when the previous line is an action lead-in ("Creating the script now.") — a bare or
# explained JSON object is a legitimate answer and must stay a final response.
_SHELL_JSON_LEAK_PATTERN = re.compile(
    r'(?:^|\n)\s*\{\s*"cmd"\s*:\s*"(?:\\.|[^"\\])*"'
    r'(?:\s*,\s*"[A-Za-z_][\w-]*"\s*:\s*(?:"(?:\\.|[^"\\])*"|true|false|null|-?\d+(?:\.\d+)?))*\s*\}\s*$',
)
_ACTION_VERBS = r"creat(?:e|ing)|writ(?:e|ing)|runn?(?:ing)?|execut(?:e|ing)|check(?:ing)?|verif(?:y|ying)|updat(?:e|ing)|install(?:ing)?|edit(?:ing)?|mak(?:e|ing)"
_SHELL_JSON_LEAK_LEADIN_PATTERN = re.compile(
    rf"^(?:(?:next|first|then|okay|ok|alright)\b[\s,—–-]*)?(?:sure,\s*)?(?:now\s+)?"
    rf"(?:let\s+me\s+|i(?:'|’)?ll\s+|i\s+will\s+|i(?:'|’)?m\s+|i\s+am\s+)?(?:{_ACTION_VERBS})\b",
    re.IGNORECASE,
)


def _leaked_tool_call_text(text: str) -> bool:
    """True when assistant text carries a tool call the model failed to emit as a structured ``function_call``."""
    if _TOOL_CALL_LEAK_PATTERN.search(text):
        return True
    match = _SHELL_JSON_LEAK_PATTERN.search(text)
    if not match:
        return False
    lead_in = text[:match.start()].strip().splitlines()
    return bool(lead_in) and bool(_SHELL_JSON_LEAK_LEADIN_PATTERN.search(lead_in[-1].strip()))

# The Codex backend rejects literal Harmony wire tokens (``invalid_prompt: Request
# blocked.``). Fullwidth bars survive format-character stripping and stay legible.
_HARMONY_CONTROL_TOKEN_RE = re.compile(r"<\|(start|end|channel|message|constrain|return|call)\|>")
_FULLWIDTH_PIPE = "\uff5c"

_TEXT_PART_TYPES = {"text", "input_text", "output_text"}
_IMAGE_PART_TYPES = {"image_url", "input_image"}
_AUDIO_PART_TYPES = {"audio", "input_audio"}
_VIDEO_PART_TYPES = {"video", "video_url", "input_video"}
_AUDIO_MEDIA_TYPES = {
    "wav": "audio/wav", "x-wav": "audio/wav", "wave": "audio/wav", "vnd.wave": "audio/wav",
    "mp3": "audio/mpeg", "mpeg": "audio/mpeg", "m4a": "audio/mp4", "x-m4a": "audio/mp4", "mp4": "audio/mp4",
    "webm": "audio/webm", "ogg": "audio/ogg",
}
_MAX_INLINE_AUDIO_URL_CHARS = 50 * 1024 * 1024
_BASE64_RE = re.compile(r"[A-Za-z0-9+/]*={0,2}")
_AUDIO_ROLE_OMISSIONS = {
    "assistant": "only user messages can carry audio",
    "tool": "this endpoint takes audio only in user messages",
}


class CodexUnsupportedVideoError(ValueError):
    """Raised when a raw video content part reaches the Codex Responses adapter."""
_OUTPUT_TEXT_TYPES = {"output_text", "text"}
_ASSISTANT_IMAGE_PLACEHOLDER = "[Assistant image omitted during replay]"
# Inline data-URL subtypes the Responses backends accept as ``input_image``. Anything else
# (SVG source, BMP, TIFF, ...) 400s the WHOLE request — and, once baked into history, every
# later turn too — so it is re-encoded to PNG, or downgraded to a text placeholder, at this
# converging seam (#29711).
# xAI decodes only JPG/PNG/WebP/ICO: a GIF answers 400 ``invalid_image`` on both wires, and
# the corrupt-image recovery then strips it, so the model replies as if nothing was attached.
_XAI_REJECTED_IMAGE_TYPES = frozenset({"image/gif"})
_INCOMPLETE_STATUSES = {"queued", "in_progress", "incomplete"}
_RESPONSE_MESSAGE_STATUSES = {"completed", "incomplete", "in_progress"}

# input[].id / function names longer than this are a non-retryable 400 ("string too
# long"). Codex message ids can run 400+ chars; Hermes ``msg_...`` ids stay under the cap.
_MAX_RESPONSES_ITEM_ID_LENGTH = 64

# Provider-executed built-in tools: declared by ``type`` alone, run server-side,
# reported via the ``*_call`` output items below; preflight passes them through.
_RESPONSES_BUILTIN_TOOL_TYPES = {
    "web_search", "web_search_preview", "file_search", "code_interpreter", "image_generation", "computer_use_preview",
    "local_shell", "clock",
}

# Server-side ``*_call`` output items. xAI leaves these ``in_progress`` even when the
# response is ``completed``, so they must NOT flip the incomplete verdict (else every
# server-search turn burns 3 fruitless continuation retries).
_CLIENT_VIDEO_CALL_TYPES = frozenset({"video_metadata_call", "video_read_call"})
_SERVER_SIDE_TOOL_CALL_TYPES = {
    "web_search_call", "file_search_call", "code_interpreter_call",
    "image_generation_call", "computer_call", "local_shell_call", "mcp_call", "clock_call",
}


# GPT-6.3 Astra Persistent reasoning timing items (public Responses API). Stateless replay must resend them in
# order within the unfinished turn, or the continuation loses its original absolute deadline
# (https://developers.openai.com/api/docs/guides/persistent-reasoning#manage-a-deadline-across-requests).
# Field whitelist per type; timing ids are REQUIRED even with store=False (unlike encrypted reasoning ids).
_TIMING_ITEM_FIELDS: dict[str, tuple[str, ...]] = {
    "reasoning_deadline": ("id", "deadline", "reason"),
    "current_time_reminder": ("id", "current_time",),
    "clock_call": ("id", "call_id", "status"),
    "clock_call_output": ("id", "call_id", "output", "status"),
}
_TIMING_ITEM_TYPES = frozenset(_TIMING_ITEM_FIELDS)
# ``incomplete_details.reason`` when the Persistent cutoff passed before the model's next step. Repeating
# ``deadline: "24h"`` does not renew it, so the turn must end instead of continuing.
REASONING_DEADLINE_EXCEEDED = "reasoning_deadline_exceeded"


def is_persistent_reasoning_request(api_kwargs: Any) -> bool:
    """Does this Responses request carry ``reasoning.experimental.persistent``?"""
    reasoning = api_kwargs.get("reasoning") if isinstance(api_kwargs, dict) else None
    experimental = reasoning.get("experimental") if isinstance(reasoning, dict) else None
    return isinstance(experimental, dict) and isinstance(experimental.get("persistent"), dict)


def downgrade_persistent_reasoning_for_toolless_request(api_kwargs: dict[str, Any], effort: str = "max") -> bool:
    """Persistent requires the hosted ``clock`` tool. A request that strips tools (iteration-limit summary)
    gets a fixed ``effort`` for THIS request only; timing items then drop in preflight. Returns True if changed."""
    if not is_persistent_reasoning_request(api_kwargs):
        return False
    reasoning = {k: v for k, v in api_kwargs["reasoning"].items() if k != "experimental"}
    reasoning["effort"] = effort
    api_kwargs["reasoning"] = reasoning
    return True


# ChatGPT web-search citation tokens: U+E200 "cite" U+E202 <ids> U+E201 (and an encoded REF form). Only
# chatgpt.com renders them; everywhere else they show as boxes around "turn0search1", and replayed they teach
# the model to write more (#168151). Dropped with the whitespace before them unless they start the line. Only a
# whole token goes: a private-use glyph on its own is the text's own character (an icon font, say).
_CITATION_TOKEN = r"(?:\ue200cite\ue202?[^\ue200\ue201\r\n]*\ue201|\ue002REF[A-Za-z0-9_+/=-]+\ue003)"
_CITATION_RE = re.compile(rf"(?<=\S)[ \t]*{_CITATION_TOKEN}|{_CITATION_TOKEN}")
_CITATION_OPENERS = (("\ue200", "\ue201"), ("\ue002", "\ue003"))


def strip_citation_markers(text: str) -> str:
    """``text`` without ChatGPT's private-use citation tokens (unchanged when it has none)."""
    if not text or not any(ch in text for ch in "\ue200\ue201\ue202\ue002"):
        return text
    return _CITATION_RE.sub("", text)


class CitationStreamScrubber:
    """``strip_citation_markers`` over streamed deltas: holds back trailing whitespace and an unterminated
    token (bounded, single line) until the next delta shows what it was; ``flush()`` at end of stream."""

    _MAX_TOKEN_CHARS = 256

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._pending, self._prev = "", ""

    def _release(self, chunk: str) -> str:
        cleaned = strip_citation_markers(self._prev + chunk)
        out = cleaned[len(self._prev):] if cleaned.startswith(self._prev) else strip_citation_markers(chunk)
        self._prev = chunk[-1:] or self._prev  # the original character: whitespace after a token goes with the next one
        return out

    def feed(self, text: str) -> str:
        buf = self._pending + (text or "")
        cut = len(buf.rstrip(" \t"))
        for opener, closer in _CITATION_OPENERS:
            start = buf.rfind(opener)
            tail = buf[start:] if start != -1 else ""
            if tail and closer not in tail and "\n" not in tail and len(tail) <= self._MAX_TOKEN_CHARS:
                cut = min(cut, len(buf[:start].rstrip(" \t")))
        self._pending = buf[cut:]
        return self._release(buf[:cut]) if cut else ""

    def flush(self) -> str:
        tail, self._pending = self._pending, ""
        return self._release(tail) if tail else ""


def _nonblank(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _nonempty_str(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value)


def _str_or_empty(value: Any) -> str:
    return "" if value is None else str(value)


def _lower_or_none(value: Any) -> Optional[str]:
    return value.strip().lower() if isinstance(value, str) else None


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a dict or an attribute-style (SDK/SimpleNamespace) object."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, default)


def _part_type(part: dict[str, Any]) -> str:
    return str(part.get("type") or "").strip().lower()


def _text_type_for(role: str) -> str:
    return "output_text" if role == "assistant" else "input_text"


def _coerce_arguments(arguments: Any) -> str:
    """Normalize replayed tool-call arguments to a non-empty JSON string."""
    if isinstance(arguments, dict):
        arguments = json.dumps(arguments, ensure_ascii=False)
    elif not isinstance(arguments, str):
        arguments = str(arguments)
    return arguments.strip() or "{}"


def _neutralize_harmony_tokens(text: str) -> str:
    """Keep Harmony source readable without emitting reserved wire tokens."""
    if not text or "<" not in text or "|" not in text:
        return text
    # No ASCII code point is a Unicode format control (Cf): str.isascii() is an O(1) flag
    # check, and other text only needs each distinct non-ASCII character categorised once.
    if text.isascii() or not any(
        unicodedata.category(char) == "Cf" for char in set(text) if char > "\x7f"
    ):
        return _HARMONY_CONTROL_TOKEN_RE.sub(rf"<{_FULLWIDTH_PIPE}\1{_FULLWIDTH_PIPE}>", text)
    # The backend strips Unicode format controls (e.g. U+200B) before its reserved-token
    # check, so match on the visible text and rewrite the original spans.
    original_positions = [i for i, char in enumerate(text) if unicodedata.category(char) != "Cf"]
    visible_text = "".join(text[i] for i in original_positions)
    result, cursor = [], 0
    for match in _HARMONY_CONTROL_TOKEN_RE.finditer(visible_text):
        start, end = original_positions[match.start()], original_positions[match.end() - 1] + 1
        result += [text[cursor:start], f"<{_FULLWIDTH_PIPE}{match.group(1)}{_FULLWIDTH_PIPE}>"]
        cursor = end
    return "".join(result) + text[cursor:]


def _neutralize_harmony_structure(value: Any) -> Any:
    """Neutralize JSON-like values (tuples → lists). A reserved token in an object *key* is
    rejected, not rewritten — renaming could desync a tool schema from the executor contract."""
    if isinstance(value, str):
        return _neutralize_harmony_tokens(value)
    if isinstance(value, (list, tuple)):
        return [_neutralize_harmony_structure(item) for item in value]
    if isinstance(value, dict):
        if any(isinstance(key, str) and _neutralize_harmony_tokens(key) != key for key in value):
            raise ValueError(
                "Reserved Harmony tokens in a JSON object key cannot be "
                "neutralized without changing its contract."
            )
        return {key: _neutralize_harmony_structure(item) for key, item in value.items()}
    return value


# --- Multimodal content helpers ---------------------------------------------

def _iter_content_parts(content: list) -> Iterator[tuple[str, Any]]:
    """Yield ``("text", str)`` / ``("image", part)`` / ``("audio", part)`` for recognized chat parts."""
    for part in content:
        if isinstance(part, str) and part:
            yield "text", part
        elif isinstance(part, dict):
            ptype = _part_type(part)
            if ptype in _TEXT_PART_TYPES and _nonempty_str(part.get("text")):
                yield "text", part["text"]
            elif ptype in _IMAGE_PART_TYPES:
                yield "image", part
            elif ptype in _AUDIO_PART_TYPES:
                yield "audio", part
            elif ptype == "input_video_reference":
                yield "video_ref", part


def _png_data_url(url: str, mime: str) -> Optional[str]:
    """PNG data URL for an inline image the backend rejects: SVG rasterized, other rasters
    re-encoded by Pillow (first frame of an animation). None when neither is possible."""
    from tools.vision_tools_image_prep import rasterize_svg_data_url
    if mime == "image/svg+xml":
        return rasterize_svg_data_url(url)
    header, _, payload = url.partition(",")
    if ";base64" not in header.lower():
        return None
    from agent.image_routing import _transcode_to_png
    try:
        png = _transcode_to_png(base64.b64decode(payload))
    except ValueError:
        return None
    return None if png is None else "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _input_image_part(
    part: dict[str, Any], role: str = "user", *, keep_empty_url: bool,
    rejected_types: frozenset = frozenset(),
) -> Optional[dict[str, Any]]:
    """Responses image part from a chat/Responses image part (``image_url`` may be a str or
    ``{url, detail}``). Assistant → text placeholder (an assistant ``input_image`` 400s every
    replay); user → ``input_image``, None for an empty url unless ``keep_empty_url``. An inline
    subtype the backend rejects (``rejected_types`` adds this backend's own refusals) is
    re-encoded to PNG; one that cannot be (SVG with no rasterizer, undecodable) → text placeholder."""
    if role == "assistant":
        return {"type": "output_text", "text": _ASSISTANT_IMAGE_PLACEHOLDER}
    url, detail = part.get("image_url"), part.get("detail")
    if isinstance(url, dict):
        url, detail = url.get("url"), url.get("detail", detail)
    if not _nonempty_str(url) and not keep_empty_url:
        return None
    url = str(url or "")
    # Lazy import: the prep module only depends on hermes_constants at import time (no cycle).
    from tools.vision_tools_image_prep import unsupported_inline_image_media_type
    mime = unsupported_inline_image_media_type(url, rejected_types)
    if mime is not None and (png_url := _png_data_url(url, mime)) is not None:
        url, mime = png_url, None
    if mime is not None:
        return {"type": "input_text", "text": f"[image omitted: {mime} is not a supported image format]"}
    image_part: dict[str, Any] = {"type": "input_image", "image_url": url}
    if _nonblank(detail):
        image_part["detail"] = detail.strip()
    return image_part


def _inline_audio_wire_part(mime: Optional[str], data: str) -> tuple[Optional[dict[str, Any]], str]:
    if mime is None:
        return None, "unsupported audio format (send wav, mp3, m4a, webm, or ogg)"
    if len(data) + len(mime) + len("data:;base64,") > _MAX_INLINE_AUDIO_URL_CHARS:
        return None, "inline audio is over the 50 MiB limit"
    if not data or len(data) % 4 or _BASE64_RE.fullmatch(data) is None:
        return None, "inline audio is not valid base64"
    return {"type": "input_audio", "audio_url": f"data:{mime};base64,{data}"}, ""


def _input_audio_part(part: dict[str, Any], role: str = "user") -> dict[str, Any]:
    """Convert Chat Completions (``input_audio: {data, format}``) or Responses (``audio_url`` /
    ``file_id``) audio parts to Responses ``input_audio``. Non-user or invalid clips degrade to
    an explicit ``[audio omitted: ...]`` text part instead of silently dropping or 400ing."""
    if role != "user":
        reason = _AUDIO_ROLE_OMISSIONS.get(role, "only user messages can carry audio")
        return {"type": _text_type_for(role), "text": f"[audio omitted: {reason}]"}
    sources = [
        k for k in ("file_id", "input_audio", "audio_url")
        if (bool(v.strip()) if isinstance(v := part.get(k), str) else bool(v))
    ]
    if len(sources) != 1:
        reason = "the clip names more than one source" if sources else "the clip has no data"
        return {"type": _text_type_for(role), "text": f"[audio omitted: {reason}]"}
    src_key = sources[0]
    val = part[src_key]
    if src_key == "file_id":
        if not isinstance(val, str) or not val.strip():
            return {"type": _text_type_for(role), "text": "[audio omitted: the clip has no data]"}
        return {"type": "input_audio", "file_id": val.strip()}
    if src_key == "input_audio":
        if not isinstance(val, dict) or not _nonblank(val.get("data")):
            return {"type": _text_type_for(role), "text": "[audio omitted: the clip has no data]"}
        mime = _AUDIO_MEDIA_TYPES.get(str(val.get("format") or "").strip().lower())
        wire, reason = _inline_audio_wire_part(mime, str(val["data"]).strip())
    else:
        if not isinstance(val, str):
            return {"type": _text_type_for(role), "text": "[audio omitted: the clip has no data]"}
        url = val.strip()
        header, _, data = url.partition(",")
        if not header.lower().startswith("data:"):
            return {"type": _text_type_for(role), "text": "[audio omitted: remote audio URLs are not supported; send the clip inline]"}
        media_type, *params = header[len("data:"):].lower().split(";")
        if "base64" not in (p.strip() for p in params):
            return {"type": _text_type_for(role), "text": "[audio omitted: inline audio must be base64-encoded]"}
        subtype = media_type.strip().removeprefix("audio/") if media_type.strip().startswith("audio/") else ""
        wire, reason = _inline_audio_wire_part(_AUDIO_MEDIA_TYPES.get(subtype), data)
    return wire if wire is not None else {"type": _text_type_for(role), "text": f"[audio omitted: {reason}]"}


def _video_reference_part(part: dict[str, Any]) -> dict[str, Any]:
    return {"type": "input_video_reference", "execution": "client", "video_id": str(part.get("video_id") or "")}


def _chat_content_to_responses_parts(
    content: Any, *, role: str = "user", rejected_image_types: frozenset = frozenset(),
) -> list[dict[str, Any]]:
    """Chat-style multimodal content → Responses API input parts ([] if not a list). Text is
    ``input_text`` (user) / ``output_text`` (assistant) — the API rejects the wrong type per role;
    ``input_image`` and ``input_audio`` are only legal on user messages. Unsupported video parts
    fail closed instead of silently turning a video request into a text-only request."""
    for part in _as_list(content):
        if isinstance(part, dict) and (ptype := _part_type(part)) in _VIDEO_PART_TYPES:
            raise CodexUnsupportedVideoError(
                f"Codex Responses does not support {ptype} input; use a video-capable provider."
            )
    text_type = _text_type_for(role)
    converted: list[dict[str, Any]] = []
    for kind, payload in _iter_content_parts(_as_list(content)):
        if kind == "text":
            converted.append({"type": text_type, "text": payload})
        elif kind == "audio":
            converted.append(_input_audio_part(payload, role))
        elif kind == "video_ref":
            if role == "user":  # only the client video_read route emits these (agent.transports.video_read)
                converted.append(_video_reference_part(payload))
        elif (part := _input_image_part(
            payload, role, keep_empty_url=False, rejected_types=rejected_image_types,
        )) is not None:
            converted.append(part)
    return converted


def _summarize_user_message_for_log(content: Any, *, sep: str = " ") -> str:
    """Flatten message content to plain text: text parts joined with ``sep`` (``" "`` for logs; ``"\\n"`` for memory
    providers feeding regexes), images → ``[N image(s)]`` marker, audio → ``[N audio clip(s)]`` marker,
    ``""`` for None, ``str(content)`` for other scalars."""
    if not isinstance(content, list):
        try:
            return _str_or_empty(content)
        except Exception:
            return ""
    parts = list(_iter_content_parts(content))
    text_bits = [payload for kind, payload in parts if kind == "text"]
    image_count = sum(1 for kind, _ in parts if kind == "image")
    audio_count = sum(1 for kind, _ in parts if kind == "audio")
    markers = []
    if image_count:
        markers.append(f"[{image_count} image{'s' if image_count != 1 else ''}]")
    if audio_count:
        markers.append(f"[{audio_count} audio clip{'s' if audio_count != 1 else ''}]")
    return " ".join(bit for bit in (*markers, sep.join(text_bits).strip()) if bit)


# --- ID helpers ---------------------------------------------------------------

def _clamp_responses_call_id(call_id: str) -> str:
    """Keep ``call_id`` within the API's 64-char cap (the codex app-server namespaces MCP call ids past it). The
    surrogate is a pure function of the original so a ``function_call`` and its ``function_call_output`` agree."""
    if len(call_id) <= _MAX_RESPONSES_ITEM_ID_LENGTH:
        return call_id
    return f"call_{hashlib.sha256(call_id.encode('utf-8', errors='replace')).hexdigest()[:32]}"


def _canonical_call_id_from_fc(response_item_id: Any) -> Optional[str]:
    """Map an ``fc_…`` item id to its canonical ``call_<suffix>``. Both sides of a replayed
    pair must derive the SAME call_id, or an oversized pair clamps to two surrogates."""
    if isinstance(response_item_id, str) and response_item_id.startswith("fc_") and len(response_item_id) > 3:
        return f"call_{response_item_id[3:]}"
    return None


def _split_responses_tool_id(raw_id: Any) -> tuple[Optional[str], Optional[str]]:
    """Split a stored tool id into (call_id, response_item_id)."""
    value = raw_id.strip() if isinstance(raw_id, str) else ""
    if "|" in value:
        call_id, response_item_id = value.split("|", 1)
        return call_id.strip() or None, response_item_id.strip() or None
    if not value:
        return None, None
    return (None, value) if value.startswith("fc_") else (value, None)


def _resolve_call_id(
    raw_call_id: Any, raw_item_id: Any, fn_name: str, arguments: Any, index: int, *, canonicalize_fc: bool,
) -> str:
    """Pick a non-blank call_id: explicit -> embedded in ``call|fc`` id -> (replay only)
    canonical ``call_<fc suffix>`` -> ``fallback_call_id`` (the one owner, so every no-argument
    spelling gets the same id here as at turn intake and persistence)."""
    embedded_call_id, embedded_response_item_id = _split_responses_tool_id(raw_item_id)
    call_id = raw_call_id if _nonblank(raw_call_id) else embedded_call_id
    if not _nonblank(call_id) and canonicalize_fc:
        call_id = _canonical_call_id_from_fc(embedded_response_item_id)
    if not _nonblank(call_id):
        call_id = fallback_call_id({"function": {"name": fn_name, "arguments": arguments}}, index)
    return call_id.strip()


def _derive_responses_function_call_id(call_id: str, response_item_id: Optional[str] = None) -> str:
    """Build a valid Responses `function_call.id` (must start with `fc_`)."""
    if isinstance(response_item_id, str) and response_item_id.strip().startswith("fc_"):
        return response_item_id.strip()
    source = (call_id or "").strip()
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "", source)
    for candidate in (source, sanitized):
        if candidate.startswith("fc_") or (candidate.startswith("call_") and len(candidate) > len("call_")):
            return candidate if candidate.startswith("fc_") else f"fc_{candidate[len('call_'):]}"
    if sanitized:
        return f"fc_{sanitized[:48]}"
    seed = source or str(response_item_id or "") or uuid.uuid4().hex
    return f"fc_{hashlib.sha1(seed.encode('utf-8'), usedforsecurity=False).hexdigest()[:24]}"


# --- Schema conversion --------------------------------------------------------

def _responses_tools(tools: Optional[list[dict[str, Any]]] = None) -> Optional[list[dict[str, Any]]]:
    """Convert chat-completions tool schemas to Responses function-tool schemas."""
    fns = [item.get("function", {}) if isinstance(item, dict) else {} for item in tools or []]
    converted = [
        {
            "type": "function", "name": fn["name"], "description": fn.get("description", ""),
            "strict": fn.get("strict") if isinstance(fn.get("strict"), bool) else False,
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
        }
        for fn in fns if _nonblank(fn.get("name"))
    ]
    return converted or None


# --- Message format conversion (chat history -> Responses input) --------------

def _normalize_responses_message_status(value: Any, *, default: str = "completed") -> str:
    """Normalize a replayed assistant message status, modulo case/hyphen spelling, so incomplete Codex
    continuation turns are not falsely marked completed."""
    status = value.strip().lower().replace("-", "_").replace(" ", "_") if isinstance(value, str) else None
    return status if status in _RESPONSE_MESSAGE_STATUSES else default


def _message_item(
    content: list[dict[str, Any]], *, status: str, item_id: Optional[str] = None, phase: Optional[str] = None,
) -> dict[str, Any]:
    """Assistant ``message`` item; ``id``/``phase`` are added only when non-empty."""
    item: dict[str, Any] = {"type": "message", "role": "assistant", "status": status, "content": content}
    item.update({k: v for k, v in (("id", item_id), ("phase", phase)) if v})
    return item


_ROLE_MESSAGE_PHASES = frozenset({"commentary", "final_answer"})


def _role_message_item(role: str, content: Any, phase: Any = None) -> dict[str, Any]:
    """Plain ``message`` input item for ``role``. ``type`` is required: llama.cpp's ``/v1/responses``
    parser rejects a typeless assistant item ("Cannot determine type of 'item'"). Assistant ``phase``
    is forwarded only for values the API accepts on input messages; others would 400."""
    item = {"type": "message", "role": role, "content": content}
    if role == "assistant" and (cleaned := _lower_or_none(phase)) in _ROLE_MESSAGE_PHASES:
        item["phase"] = cleaned
    return item


def _assistant_message_item(
    raw: dict[str, Any], content: list[dict[str, Any]], *, drop_replay_item_ids: bool,
    current_issuer_kind: Optional[str] = None,
) -> dict[str, Any]:
    """Replayable assistant ``message`` item from a stored one. ``id`` is kept only when short enough and never on an
    endpoint that binds ids to a backend connection (``drop_replay_item_ids``; stale → 401); ``phase`` is preserved
    per OpenAI's cache guidance.
    The ChatGPT Codex backend additionally rejects ids that do not begin with ``msg`` (foreign Responses issuers
    mint short UUIDs), so those are dropped there while other issuers' policies are unchanged."""
    item_id, phase = raw.get("id"), raw.get("phase")
    keep_id = not drop_replay_item_ids and _nonblank(item_id) and len(item_id.strip()) <= _MAX_RESPONSES_ITEM_ID_LENGTH
    if keep_id and current_issuer_kind == "codex_backend" and not item_id.strip().startswith("msg"):
        keep_id = False
    return _message_item(
        content, status=_normalize_responses_message_status(raw.get("status")),
        item_id=item_id.strip() if keep_id else None, phase=phase.strip() if _nonblank(phase) else None,
    )


class _ReplayItem(NamedTuple):
    position: int | float
    wire: dict[str, Any]

    @classmethod
    def from_stored(cls, raw: dict[str, Any], wire: dict[str, Any]) -> _ReplayItem:
        index = raw.get("_codex_output_index")
        # Stable sort leaves unindexed (legacy) rows in their original bucket order.
        legacy_position = float("inf") if wire["type"] == "function_call" else -1
        return cls(index if type(index) is int and index >= 0 else legacy_position, wire)


def _replay_reasoning_items(
    msg: dict[str, Any], *, seen_item_ids: set, current_issuer_kind: Optional[str],
    current_issuer_model: Optional[str] = None, native_compaction_eligible: bool,
) -> list[_ReplayItem]:
    """Replay persisted encrypted reasoning/compaction items for one assistant turn. Skips duplicate
    ids, ``compaction`` checkpoints unless THIS request carries ``context_management`` (else a persisted
    checkpoint erases pre-checkpoint history on a model that cannot decrypt it), and items stamped by
    another issuer or model (HTTP 400). Items without a model stamp (legacy or unstamped) replay on a
    matching issuer. ``id`` (store=False lookups 404) and the Hermes provenance fields are stripped."""
    global _CROSS_ISSUER_WARN_EMITTED
    replayed: list[_ReplayItem] = []
    for ri in _as_list(msg.get("codex_reasoning_items")):
        if not (isinstance(ri, dict) and ri.get("encrypted_content")):
            continue
        item_id = ri.get("id")
        if (item_id and item_id in seen_item_ids) or (
            ri.get("type") == "compaction" and (not native_compaction_eligible or not is_usable_checkpoint(ri))
        ):
            continue
        item_issuer = _canonical_issuer_kind(ri.get("_issuer_kind"))
        item_model = ri.get("_issuer_model")
        foreign_issuer = current_issuer_kind is not None and item_issuer is not None and item_issuer != current_issuer_kind
        # No model stamp → trust the endpoint stamp. Native compaction checkpoints and reasoning persisted
        # before model stamping carry none; dropping them would erase every existing session's context
        # once. A wrong guess is caught by the invalid_encrypted_content 400 classifier, whose first rung
        # strips exactly these unverified (unstamped / sibling-family) items.
        foreign_model = not _model_can_read_blob(current_issuer_kind, item_model, current_issuer_model)
        if foreign_issuer or foreign_model:
            if not _CROSS_ISSUER_WARN_EMITTED:
                logger.warning(
                    "Dropping reasoning item minted by %s/%s while calling %s/%s — encrypted_content is "
                    "sealed to its issuer and model. This happens when a session switches model mid-conversation.",
                    item_issuer, item_model, current_issuer_kind, current_issuer_model,
                )
                _CROSS_ISSUER_WARN_EMITTED = True
            continue
        wire = {k: v for k, v in ri.items() if k not in ("id", "_issuer_kind", "_issuer_model", "_codex_output_index")}
        replayed.append(_ReplayItem.from_stored(ri, wire))
        if item_id:
            seen_item_ids.add(item_id)
    return replayed


def _replay_message_items(
    msg: dict[str, Any], *, drop_replay_item_ids: bool, current_issuer_kind: Optional[str] = None,
) -> list[_ReplayItem]:
    """Replay exact assistant message items (id/phase) for prefix-cache hits.

    A ``msg_*`` id minted in the same response as a ``reasoning`` item is bound to that item's ``rs_*`` id,
    which ``_replay_reasoning_items`` always strips (store=False). Replaying the message id alone is a
    deterministic HTTP 400 ("provided without its required 'reasoning' item", #97427/#97442), so the message
    id is dropped whenever its turn carried encrypted reasoning — replayed, suppressed, foreign-issuer or
    trimmed by the transport (``codex_reasoning_trimmed``) — and the message goes out as content/status/phase
    only. Reasoning-free turns keep their id.
    """
    # A compaction merge carries its summary into the items; items without it were persisted before
    # merges did (stale), so serialize the rewritten content instead.
    if msg.get("codex_message_items") and is_compaction_summary_message(msg) and not any(
        _SUMMARY_END_MARKER in _str_or_empty(part.get("text"))
        for item in _as_list(msg["codex_message_items"]) if isinstance(item, dict)
        for part in _as_list(item.get("content")) if isinstance(part, dict)
    ):
        return []
    replayed: list[_ReplayItem] = []
    linked_to_reasoning = bool(msg.get("codex_reasoning_trimmed")) or any(
        isinstance(ri, dict) and ri.get("encrypted_content") for ri in _as_list(msg.get("codex_reasoning_items"))
    )
    for raw_item in _as_list(msg.get("codex_message_items")):
        if not (isinstance(raw_item, dict) and raw_item.get("type") == "message" and raw_item.get("role") == "assistant"):
            continue
        content = [
            {"type": "output_text", "text": strip_citation_markers(_str_or_empty(part.get("text", "")))}
            for part in _as_list(raw_item.get("content"))
            if isinstance(part, dict) and str(part.get("type") or "").strip() in _OUTPUT_TEXT_TYPES
        ]
        if content:
            if linked_to_reasoning and raw_item.get("id"):
                raw_item = {k: v for k, v in raw_item.items() if k != "id"}
            wire = _assistant_message_item(
                raw_item, content, drop_replay_item_ids=drop_replay_item_ids, current_issuer_kind=current_issuer_kind,
            )
            replayed.append(_ReplayItem.from_stored(raw_item, wire))
    return replayed


def _replay_timing_items(
    msg: dict[str, Any], *, current_issuer_kind: Optional[str], current_issuer_model: Optional[str],
) -> list[_ReplayItem]:
    """Persistent timing items (``reasoning_deadline``/``current_time_reminder``/``clock_call[_output]``) of one
    assistant row of the CURRENT turn, in output order. Replays only on the issuer and model that minted them;
    preflight drops them again unless the request itself is Persistent."""
    replayed: list[_ReplayItem] = []
    for ri in _as_list(msg.get("codex_reasoning_items")):
        if not (isinstance(ri, dict) and ri.get("type") in _TIMING_ITEM_TYPES):
            continue
        item_issuer = _canonical_issuer_kind(ri.get("_issuer_kind"))
        item_model = ri.get("_issuer_model")
        if item_issuer is None or item_issuer != current_issuer_kind or not item_model:
            continue
        if _wire_model_identity(item_model) != _wire_model_identity(current_issuer_model):
            continue
        wire = {"type": ri["type"], **{k: ri[k] for k in _TIMING_ITEM_FIELDS[ri["type"]] if ri.get(k) is not None}}
        replayed.append(_ReplayItem.from_stored(ri, wire))
    return replayed


class _WireCallIds:
    """Per-request wire ids for replayed tool pairs.

    Stored call ids are minted per turn (``terminal:0``, ``terminal:1``…), so the same id recurs on
    later turns of one session. Replayed verbatim, strict Responses validators reject the whole
    request with 400 "Duplicate function_call_output for call_id" and every retry of the turn fails
    identically (#102629, #111231). Every occurrence past the first gets a ``_dup<n>`` wire id; the
    matching tool output pops the id its ``function_call`` was given, in call order, so pairs stay
    intact and the stored history is untouched.
    """

    def __init__(self) -> None:
        self._seen: dict[str, int] = {}
        self._queue: dict[str, list[str]] = {}

    def for_call(self, call_id: str) -> str:
        base = _clamp_responses_call_id(call_id)
        n = self._seen.get(base, 0)
        self._seen[base] = n + 1
        wire = base if n == 0 else _clamp_responses_call_id(f"{base}_dup{n}")
        self._queue.setdefault(base, []).append(wire)
        return wire

    def for_output(self, call_id: str) -> str:
        base = _clamp_responses_call_id(call_id)
        queue = self._queue.get(base)
        return queue.pop(0) if queue else base


def _replay_tool_call_items(
    msg: dict[str, Any], *, start_index: int, wire_ids: Optional[_WireCallIds] = None,
    video_calls: Optional[dict[str, str]] = None, active_variant_ids: Optional[dict[str, str]] = None,
) -> list[_ReplayItem]:
    """Convert an assistant message's ``tool_calls`` into ``function_call`` items; with ``video_calls``
    (client ``video_read`` route) a stored video call goes back as its original item, recorded there
    by call id so its tool result becomes the matching ``*_call_output``."""
    from agent.transports.video_read import VIDEO_READ_TOOL, call_item
    from session_rules.recovery import unique_variant_map
    from session_rules.turns import tool_call_id_variants
    replayed: list[_ReplayItem] = []
    if active_variant_ids is not None:
        active_variant_ids.clear()
    variant_pairs: list[tuple[frozenset[str], str]] = []
    for tc in _as_list(msg.get("tool_calls")):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", {})
        fn_name, arguments = fn.get("name"), fn.get("arguments", "{}")
        if not _nonblank(fn_name):
            continue
        index = start_index + len(replayed)
        call_id = _resolve_call_id(tc.get("call_id"), tc.get("id"), fn_name, arguments, index, canonicalize_fc=True)
        if active_variant_ids is not None:
            variant_pairs.append((tool_call_id_variants(tc), call_id))
        if video_calls is not None and fn_name == VIDEO_READ_TOOL:
            wire_call_id = wire_ids.for_call(call_id) if wire_ids else _clamp_responses_call_id(call_id)
            if (video_item := call_item(arguments, wire_call_id)) is not None:
                video_calls[call_id] = video_item["type"]
                replayed.append(_ReplayItem.from_stored(tc, video_item))
                continue
        wire_call_id = wire_ids.for_call(call_id) if wire_ids else _clamp_responses_call_id(call_id)
        replayed.append(_ReplayItem.from_stored(tc, {
            "type": "function_call", "call_id": wire_call_id,
            "name": coerce_tool_name(fn_name, fallback="fn"), "arguments": _coerce_arguments(arguments),
            **replay_namespace_identity(tc, fn_name, call_id, wire_call_id),
        }))
    if active_variant_ids is not None:
        active_variant_ids.update(unique_variant_map(variant_pairs))
    return replayed


def _tool_output_items(
    msg: dict[str, Any], *, tool_audio: bool = False, wire_ids: Optional[_WireCallIds] = None,
    video_calls: Optional[dict[str, str]] = None, active_variant_ids: Optional[dict[str, str]] = None,
    rejected_image_types: frozenset = frozenset(),
) -> list[dict[str, Any]]:
    """Convert a tool-role message to ``[function_call_output]`` (``[]`` if unpairable). ``tool_audio``:
    the route takes ``input_audio`` in a tool result. Only the ChatGPT Codex backend is proven to (as Codex
    CLI sends it); the public Responses API documents audio in user messages only, so elsewhere the clip
    becomes an explicit omission rather than a part that could 400 every later turn."""
    raw_tool_call_id = msg.get("tool_call_id")
    mapped_call_id = (
        active_variant_ids.get(raw_tool_call_id)
        if (active_variant_ids and isinstance(raw_tool_call_id, str)) else None
    )
    if mapped_call_id:
        call_id = mapped_call_id
    else:
        call_id, tool_response_item_id = _split_responses_tool_id(raw_tool_call_id)
        if not _nonblank(call_id):
            # Legacy fc_-only ids canonicalize to the same ``call_<suffix>`` the
            # assistant side synthesizes, so a >64-char pair clamps identically.
            call_id = _canonical_call_id_from_fc(tool_response_item_id)
            if call_id is None and _nonblank(raw_tool_call_id):
                call_id = raw_tool_call_id.strip()
    if not _nonblank(call_id):
        return []
    tool_content = msg.get("content")
    if video_calls and call_id in video_calls:
        from agent.transports.video_read import output_item
        wire_call_id = wire_ids.for_output(call_id) if wire_ids else _clamp_responses_call_id(call_id)
        return [output_item(video_calls[call_id], wire_call_id, tool_content)]
    # ``output`` may be a string or an ``input_text``/``input_image``/``input_audio`` array.
    is_parts = isinstance(tool_content, list)
    parts_role = "user" if tool_audio else "tool"
    output_value: Any = (
        (_chat_content_to_responses_parts(tool_content, role=parts_role, rejected_image_types=rejected_image_types) or "")
        if is_parts else str(tool_content or "")
    )
    wire_call_id = wire_ids.for_output(call_id) if wire_ids else _clamp_responses_call_id(call_id)
    return [{"type": "function_call_output", "call_id": wire_call_id, "output": output_value}]


def _chat_messages_to_responses_input(
    messages: list[dict[str, Any]], *, is_xai_responses: bool = False, drop_replay_item_ids: bool = False,
    replay_encrypted_reasoning: bool = True, current_issuer_kind: Optional[str] = None,
    current_issuer_model: Optional[str] = None, native_compaction_eligible: bool = False,
    client_video_read: bool = False,
) -> list[dict[str, Any]]:
    """Convert internal chat-style messages to Responses input items.

    ``client_video_read``: the request declares the client ``video_read`` tool (OpenAI API + a video-reading
    model, decided by the transport): labelled video groups in user messages become ``input_video_reference``
    parts and stored video calls replay as their original items (``agent.transports.video_read``).

    ``is_xai_responses``: signature compatibility only (xAI DOES replay encrypted reasoning).
    ``replay_encrypted_reasoning``: per-session kill switch, threaded False by
    ``AIAgent._disable_codex_reasoning_replay`` after a repeat ``invalid_encrypted_content`` 400.
    ``drop_replay_item_ids``: drops ``id`` from replayed message items (endpoint quirk ``replay_item_ids=False``).
    ``current_issuer_kind`` / ``current_issuer_model``: provenance guard; items stamped by another issuer or
    model drop. Legacy items carrying only an endpoint stamp replay on a matching issuer.
    ``native_compaction_eligible``: THIS request carries ``context_management``; gates both replaying ``compaction``
    checkpoints and ``prune_pre_checkpoint_items``. Checkpoints persist across model swaps / compression flips / resume,
    so without the gate one checkpoint would erase pre-checkpoint history on a model that cannot decrypt it (lossless:
    local history is never truncated).

    Earlier (PR #26644, May 2026) we believed xAI's OAuth/SuperGrok ``/v1/responses`` surface rejected
    replayed ``encrypted_content`` reasoning items minted by prior turns, and we stripped them. That
    decision was wrong — xAI explicitly relies on Hermes threading encrypted reasoning back across turns for
    cross-turn coherence (the whole point of their partnership integration). We now replay encrypted
    reasoning on every Responses transport (xAI, native Codex, custom relays) and let xAI tell us explicitly
    if a specific surface ever rejects a payload.
    Some backends bind these ids to a specific backend "connection" — credential-pool rotation, a gateway
    restart, or routine load-balancer churn between turns all invalidate it — and reject a stale id with HTTP 401
    "input item ID does not belong to this connection" even for short ids (see #32716). ``phase``/``status``/
    ``content`` are still replayed there; only ``id`` is unsafe to reuse across such a connection.
    ``native_compaction_eligible`` mirrors, for THIS request, the decision made by
    ``modes.native.native_compaction_context_management`` — it is True only when that gate returned a
    payload, i.e. when the request actually carries ``context_management``. It controls two things that must
    never outlive the gate: replaying ``type: "compaction"`` checkpoint items, and restructuring the wire
    around them (``prune_pre_checkpoint_items``). Checkpoints are persisted in the ``codex_reasoning_items``
    sidecar and survive a mid-session model swap, a ``compression.enabled: false`` flip, the rejection kill
    switch and a resumed session; without this flag a single captured checkpoint would keep deleting every
    pre-checkpoint item from every later request, on a model that cannot decrypt the blob (#85914). Default
    False = pre-feature wire, which is also correct for every caller that never sends ``context_management``
    (auxiliary/compression client, ad-hoc ``convert_messages``). Dropping the checkpoint costs nothing:
    Hermes' local history is never truncated by native compaction, so the full conversation is still on the
    wire.
    """
    if native_compaction_eligible:  # stored rows sent as they are (manual compaction): the recall their provenance attests
        from agent.memory_context import mark_stored_recall_spans
        messages = mark_stored_recall_spans(messages)
    items: list[dict[str, Any]] = []
    # Parallel to ``items``: source chat message per item. Pruning reads a summary
    # carrier's provenance from the source; the converted item may be a lossy shape.
    # Pruning needs this to read a canonical summary carrier's up-to-date, provenance-tagged content
    # directly — the converted `item` can be a lossy shape (stale exact-replay, or a typed
    # `function_call_output` wrapper) that no longer carries it (#90976).
    item_sources: list[Optional[dict[str, Any]]] = []
    seen_item_ids: set = set()
    wire_ids = _WireCallIds()
    active_variant_ids: dict[str, str] = {}
    if client_video_read:
        from agent.transports.video_read import references_allowed, replace_video_groups
        # A tool-free request (``video_read.frames_only``) declares no video_read: keep the frames groups.
        client_video_read = references_allowed()
    video_calls: Optional[dict[str, str]] = {} if client_video_read else None
    # The ChatGPT Codex backend rejects a role message whose ``content`` is a plain string with
    # ``{"detail": "Unsupported content type"}`` (400) — even a single user turn with no replay state
    # (#51512). It accepts only typed parts, so string text goes out as ``input_text``/``output_text``
    # there; other Responses routes keep the string shorthand they have always received.
    typed_text_only = current_issuer_kind == "codex_backend"
    rejected_image_types = _XAI_REJECTED_IMAGE_TYPES if current_issuer_kind == "xai_responses" else frozenset()
    def emit(new_items: list[dict[str, Any]], msg: dict[str, Any]) -> None:
        items.extend(new_items)
        item_sources.extend([msg] * len(new_items))
    # Timing items replay only for the unfinished turn: a new user turn renews the deadline (``turn_start``);
    # an internal continuation row (stop-gate nudge, incomplete retry) stays inside the same turn.
    current_turn_start = max(
        (i for i, m in enumerate(messages)
         if isinstance(m, dict) and m.get("role") == "user" and not m.get("_turn_continuation")), default=-1,
    )
    for msg_index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool":
            emit(_tool_output_items(
                msg, tool_audio=current_issuer_kind == "codex_backend", wire_ids=wire_ids,
                video_calls=video_calls, active_variant_ids=active_variant_ids,
                rejected_image_types=rejected_image_types,
            ), msg)
            continue
        if role not in {"user", "assistant"}:
            continue
        content = msg.get("content", "")
        if client_video_read and role == "user":
            content = replace_video_groups(content)[0]
        content_parts = _chat_content_to_responses_parts(  # [] unless a list
            content, role=role, rejected_image_types=rejected_image_types,
        )
        text_type = _text_type_for(role)
        content_text = (
            "".join(p["text"] for p in content_parts if p["type"] == text_type)
            if isinstance(content, list) else _str_or_empty(content)
        )
        if role == "assistant":  # history stored before the adapter stripped citation tokens
            content_text = strip_citation_markers(content_text)
        def wire_content(value: Any) -> Any:
            return [{"type": text_type, "text": value}] if typed_text_only and isinstance(value, str) else value
        if role == "user":
            active_variant_ids.clear()
            emit([_role_message_item(role, wire_content(content_parts or content_text))], msg)
            continue
        reasoning_items = [] if not replay_encrypted_reasoning else _replay_reasoning_items(
            msg, seen_item_ids=seen_item_ids, current_issuer_kind=current_issuer_kind,
            current_issuer_model=current_issuer_model, native_compaction_eligible=native_compaction_eligible,
        )
        message_items = _replay_message_items(
            msg, drop_replay_item_ids=drop_replay_item_ids, current_issuer_kind=current_issuer_kind,
        )
        fallback = None
        if not message_items:
            fallback = content_parts or (content_text if content_text.strip() else "" if reasoning_items else None)
        timing_items = _replay_timing_items(
            msg, current_issuer_kind=current_issuer_kind, current_issuer_model=current_issuer_model,
        ) if msg_index > current_turn_start else []
        start_index = len(items) + len(reasoning_items) + len(message_items) + (fallback is not None)
        tool_items = _replay_tool_call_items(
            msg, start_index=start_index, wire_ids=wire_ids, video_calls=video_calls,
            active_variant_ids=active_variant_ids,
        )
        replay = [i.wire for i in sorted(
            [*reasoning_items, *timing_items, *message_items, *tool_items], key=lambda i: i.position,
        )]
        # A function_call already follows its reasoning. Inventing an empty assistant
        # message between them changes the replayed turn (Muse can emit corrupt finals).
        # Keep a follower only for reasoning with no other following item, and make it
        # non-empty: strict Responses-compatible providers reject "" with 400.
        if fallback is not None and not (fallback == "" and tool_items):
            follower = " " if fallback == "" else fallback
            before_calls = next((i for i, item in enumerate(replay) if item["type"] == "function_call"), len(replay))
            replay.insert(before_calls, _role_message_item("assistant", wire_content(follower), msg.get("phase")))
        emit(replay, msg)
    # The server renders nothing placed before a compaction item, so pre-checkpoint history is
    # dead weight and plaintext asks / merged summaries silently vanish. Keep the newest checkpoint
    # first, retain pre-checkpoint USER and SUMMARY messages within a token budget, leave the tail.
    # Native server-side compaction: when a replayed checkpoint is present, restructure the wire around it.
    # Gated on the CURRENT request's native eligibility, not merely on the presence of a checkpoint: a
    # persisted checkpoint outlives the gate, and pruning for a request that carries no
    # ``context_management`` deletes history the server never compacted. ``item_sources`` (parallel to
    # ``items``) carries the raw chat message each converted item came from. A canonical summary carrier's
    # content can be lost or gone stale by the time it becomes a Responses item — a merge-into-tail
    # tool-result carrier becomes a typed ``function_call_output`` (no ``content``/``role`` at all), and a
    # merge-into-tail assistant carrier can be shadowed by a stale exact ``codex_message_items`` replay from
    # before the merge rewrote its content. Pruning reads the source message's own up-to-date,
    # provenance-tagged content directly instead of trying to recover it from whatever shape the conversion
    # produced (#90976).
    if not native_compaction_eligible:
        return items
    from agent.compaction.modes.native import prune_pre_checkpoint_items
    return prune_pre_checkpoint_items(items, item_sources=item_sources)


class ResponsesRouteFlags(NamedTuple):
    """Which special Responses-API route an agent is talking to. Single owner of the
    codex/xai predicates and the endpoint quirks — every site must call :func:`classify_responses_route`.

    Every site that needs these flags (request kwargs build, preflight estimation, silent- reject hints)
    must call :func:`classify_responses_route` instead of re-implementing the string comparisons inline —
    inline copies drift (backend-identity class: #22548/#70893/#59561/#72468).
    """
    is_codex_backend: bool
    is_xai_responses: bool
    endpoint: ResponsesEndpointQuirks


def responses_wire_route(agent):
    from agent.compaction.modes.native import native_compaction_context_management
    is_codex_backend, is_xai_responses, endpoint = classify_responses_route(agent)
    context_management = native_compaction_context_management(agent, is_codex_backend=is_codex_backend,
        is_xai_responses=is_xai_responses, endpoint=endpoint)
    return endpoint, dict(is_codex_backend=is_codex_backend, is_xai_responses=is_xai_responses,
        replay_encrypted_reasoning=bool(getattr(agent, "_codex_reasoning_replay_enabled", True)),
        context_management=context_management)


def classify_responses_route(agent: Any) -> ResponsesRouteFlags:
    """Classify the agent's Responses route from provider + base URL. Host checks are
    exact-host-or-subdomain, never substring (``evil.com/chatgpt.com`` is not ChatGPT)."""
    from utils import base_url_hostname
    provider = getattr(agent, "provider", None)
    base_url = str(getattr(agent, "base_url", "") or "")
    hostname = str(getattr(agent, "_base_url_hostname", "") or "").lower() or base_url_hostname(base_url)
    lower = str(getattr(agent, "_base_url_lower", "") or base_url).lower()
    def _host_is(domain: str) -> bool:
        return hostname == domain or hostname.endswith("." + domain)
    return ResponsesRouteFlags(
        is_codex_backend=provider == "openai-codex" or (_host_is("chatgpt.com") and "/backend-api/codex" in lower),
        is_xai_responses=provider in {"xai", "xai-oauth"} or hostname in {"api.x.ai", "cli-chat-proxy.grok.com"},
        endpoint=responses_endpoint_quirks(base_url),
    )


class NativeReplayRoute(NamedTuple):
    """Everything that can change checkpoint replay without changing the transcript."""
    is_xai_responses: bool
    drop_replay_item_ids: bool
    replay_encrypted_reasoning: bool
    current_issuer_kind: str
    current_issuer_model: Optional[str]


def native_replay_route(agent: Any) -> Optional[NativeReplayRoute]:
    """Resolve eligibility and provenance before looking at any stored checkpoint."""
    if getattr(agent, "api_mode", None) != "codex_responses":
        return None
    route = classify_responses_route(agent)._asdict()
    from agent.compaction.modes.native import native_compaction_context_management
    from agent.fast_mode import effective_request_overrides
    if not native_compaction_context_management(agent, **route):
        return None
    # The wire model may be rewritten per request (fast mode); provenance must match what the transport stamps.
    effective_model = effective_request_overrides(agent).get("model", getattr(agent, "model", None))
    return NativeReplayRoute(
        is_xai_responses=route["is_xai_responses"],
        drop_replay_item_ids=not route["endpoint"].replay_item_ids,
        replay_encrypted_reasoning=bool(getattr(agent, "_codex_reasoning_replay_enabled", True)),
        current_issuer_kind=_classify_responses_issuer(base_url=getattr(agent, "base_url", None), **route),
        current_issuer_model=_wire_model_identity(effective_model),
    )


def native_responses_replay_items(
    route: Optional[NativeReplayRoute], messages: list[dict[str, Any]]
) -> Optional[list[dict[str, Any]]]:
    """Build the native-compaction-eligible wire items, or ``None`` when ineligible."""
    if route is None or not isinstance(messages, list):
        return None
    try:
        # Stored history keeps enriched request text separate. Mirror request construction
        # without changing the rows used for anchors or persisted chat display. The recall each row owns is read from its
        # provenance against what it sends (its sidecar) before the sidecars replace the text.
        from agent.memory_context import mark_stored_recall_spans
        messages = mark_stored_recall_spans(messages, fresh=True)
        if any("api_content" in msg for msg in messages):
            from agent.turn_context import substitute_api_content
            messages = [dict(msg) for msg in messages]
            for msg in messages:
                substitute_api_content(msg)
        return _chat_messages_to_responses_input(messages, **route._asdict(), native_compaction_eligible=True)
    except Exception:
        logger.debug(
            "native Responses replay conversion failed; using the generic fallback",
            exc_info=True,
        )
        return None


def has_replayable_native_compaction_checkpoint(
    agent: Any, messages: list[dict[str, Any]]
) -> bool:
    """Whether the current route would replay a persisted native checkpoint."""
    items = native_responses_replay_items(native_replay_route(agent), messages)
    if items is None:
        return False
    return has_compaction_checkpoint(items)


def estimate_native_responses_preflight_tokens(
    agent: Any, messages: list[dict[str, Any]], *, system_prompt: str = "", tools: Optional[list[dict[str, Any]]] = None,
) -> Optional[int]:
    """Estimate tokens for the checkpoint-pruned Responses payload (the full transcript overstates a natively compacted
    session and fires local compression needlessly). None when native compaction is not proven eligible or conversion fails.

    Automatic preflight previously counted the full durable transcript. On a natively compacted Codex
    session that overstates the wire by several times and fires local compression against history the main
    request will never send (#96155).
    """
    items = native_responses_replay_items(native_replay_route(agent), messages)
    if items is None:
        return None
    from agent.model_metadata import estimate_request_tokens_rough
    return estimate_request_tokens_rough(items, system_prompt=system_prompt or "", tools=tools)


# --- Input preflight / validation --------------------------------------------

class _PreflightCtx(NamedTuple):
    sanitize_text: Callable[[str], str]
    sanitize_harmony_tokens: bool
    drop_replay_item_ids: bool
    seen_ids: set
    persistent: bool = False


def _preflight_function_call(item: dict[str, Any], idx: int, ctx: _PreflightCtx) -> dict[str, Any]:
    call_id, name = item.get("call_id"), item.get("name")
    if not _nonblank(call_id):
        raise ValueError(f"Codex Responses input[{idx}] function_call is missing call_id.")
    if not _nonblank(name):
        raise ValueError(f"Codex Responses input[{idx}] function_call is missing name.")
    result = {
        "type": "function_call", "call_id": call_id.strip(), "name": coerce_tool_name(name, fallback="fn"),
        "arguments": ctx.sanitize_text(_coerce_arguments(item.get("arguments", "{}"))),
    }
    if (namespace := item.get("namespace")) is not None:
        if not is_namespace_name(namespace) or not is_namespace_name(name) or not is_namespace_name(call_id):
            raise ValueError("Invalid Responses namespace function history identity")
        result["namespace"] = namespace
    return result


def _preflight_function_call_output(item: dict[str, Any], idx: int, ctx: _PreflightCtx) -> dict[str, Any]:
    call_id = item.get("call_id")
    if not _nonblank(call_id):
        raise ValueError(f"Codex Responses input[{idx}] function_call_output is missing call_id.")
    output = item.get("output", "")
    if isinstance(output, list):
        # Multimodal tool result: keep recognised input_text/input_image/input_audio parts, drop the rest (4xx otherwise).
        cleaned: list[dict[str, Any]] = []
        for part in output:
            ptype = _part_type(part) if isinstance(part, dict) else None
            if ptype == "input_text" and _nonempty_str(part.get("text")):
                cleaned.append({"type": "input_text", "text": ctx.sanitize_text(part["text"])})
            elif ptype == "input_image" and _nonempty_str(part.get("image_url")):
                cleaned.append(_input_image_part(part, keep_empty_url=False))
            elif ptype in _AUDIO_PART_TYPES:
                cleaned.append(_input_audio_part(part))
        output_value: Any = cleaned or ""
    else:
        output_value = ctx.sanitize_text(_str_or_empty(output))
    return {"type": "function_call_output", "call_id": call_id.strip(), "output": output_value}


def _preflight_video_item(item: dict[str, Any], idx: int, ctx: _PreflightCtx) -> dict[str, Any]:
    """Client ``video_read`` call / output items (built by ``agent.transports.video_read``): forwarded as built."""
    if not _nonblank(item.get("call_id")):
        raise ValueError(f"Codex Responses input[{idx}] {item.get('type')} is missing call_id.")
    return dict(item)


def _preflight_encrypted(item: dict[str, Any], idx: int, ctx: _PreflightCtx) -> Optional[dict[str, Any]]:
    """``reasoning`` / ``compaction`` items: opaque, issuer-sealed; forward only API-defined fields."""
    encrypted = item.get("encrypted_content")
    if not _nonempty_str(encrypted):
        return None
    if item["type"] == "compaction":
        return {"type": "compaction", "encrypted_content": encrypted} if is_usable_checkpoint(item) else None
    # ``id`` is used only for local dedup and NOT forwarded (store=False → server-side 404).
    item_id = item.get("id")
    if _nonempty_str(item_id):
        if item_id in ctx.seen_ids:
            return None
        ctx.seen_ids.add(item_id)
    summary = _as_list(item.get("summary"))
    return {
        "type": "reasoning", "encrypted_content": encrypted,
        "summary": _neutralize_harmony_structure(summary) if ctx.sanitize_harmony_tokens else summary,
    }


def _preflight_message(item: dict[str, Any], idx: int, ctx: _PreflightCtx) -> dict[str, Any]:
    # Only replayed assistant output (a list-content item carrying id/status) takes the strict path
    # below. Phase alone is no replay marker: the converter's plain role items carry it too, and
    # preflight must not synthesize a status or reject user image parts for them.
    content = item.get("content")
    is_replayed_assistant = (
        item.get("role") == "assistant" and isinstance(content, list)
        and any(key in item for key in ("id", "status"))
    )
    if not is_replayed_assistant:
        return _preflight_role_message(item, idx, ctx)
    normalized_content = []
    for part_idx, part in enumerate(content):
        if not isinstance(part, dict):
            raise ValueError(f"Codex Responses input[{idx}] message content[{part_idx}] must be an object.")
        part_type = part.get("type")
        if part_type not in _OUTPUT_TEXT_TYPES:
            raise ValueError(
                f"Codex Responses input[{idx}] message content[{part_idx}] has unsupported type {part_type!r}."
            )
        normalized_content.append({"type": "output_text", "text": ctx.sanitize_text(_str_or_empty(part.get("text", "")))})
    if not normalized_content:
        raise ValueError(f"Codex Responses input[{idx}] message item must contain at least one text part.")
    return _assistant_message_item(item, normalized_content, drop_replay_item_ids=ctx.drop_replay_item_ids)


def _preflight_role_message(item: dict[str, Any], idx: int, ctx: _PreflightCtx) -> dict[str, Any]:
    """``user``/``assistant``/``developer`` role message, typed or untyped; string content or Responses parts."""
    role = item.get("role")
    if role not in {"user", "assistant", "developer"}:
        raise ValueError(
            f"Codex Responses input[{idx}] has unsupported item shape (type={item.get('type')!r}, role={role!r})."
        )
    content = item.get("content", "")
    if not isinstance(content, list):
        return _role_message_item(role, ctx.sanitize_text(_str_or_empty(content)), item.get("phase"))
    # Parts are already Responses-shaped; validate and re-type text for the role.
    # Unlike history conversion, empty text / empty image urls are kept, not dropped.
    text_type = _text_type_for(role)
    validated: list[dict[str, Any]] = []
    for part_idx, part in enumerate(content):
        if isinstance(part, str):
            if part:
                validated.append({"type": text_type, "text": ctx.sanitize_text(part)})
        elif not isinstance(part, dict):
            raise ValueError(f"Codex Responses input[{idx}].content[{part_idx}] must be an object or string.")
        elif (ptype := _part_type(part)) in _TEXT_PART_TYPES:
            text = part.get("text", "")
            text = text if isinstance(text, str) else str(text or "")
            validated.append({"type": text_type, "text": ctx.sanitize_text(text)})
        elif ptype in _IMAGE_PART_TYPES:
            validated.append(_input_image_part(part, role, keep_empty_url=True))
        elif ptype in _AUDIO_PART_TYPES:
            validated.append(_input_audio_part(part, role))
        elif ptype == "input_video_reference" and role == "user":
            validated.append(_video_reference_part(part))
        else:
            raise ValueError(
                f"Codex Responses input[{idx}].content[{part_idx}] has unsupported type {part.get('type')!r}."
            )
    return _role_message_item(role, validated, item.get("phase"))


def _preflight_timing_item(item: dict[str, Any], idx: int, ctx: _PreflightCtx) -> Optional[dict[str, Any]]:
    """Persistent timing item: whitelisted fields only; dropped unless the request is Persistent (a summary
    or an effort toggle sends no ``clock``/deadline, and orphaned timing items would 400)."""
    if not ctx.persistent:
        return None
    item_type = item["type"]
    if item_type in {"clock_call", "clock_call_output"} and not _nonblank(item.get("call_id")):
        raise ValueError(f"Codex Responses input[{idx}] {item_type} is missing call_id.")
    return {"type": item_type, **{k: item[k] for k in _TIMING_ITEM_FIELDS[item_type] if item.get(k) is not None}}


_PREFLIGHT_ITEM_HANDLERS: dict[str, Callable[..., Optional[dict[str, Any]]]] = {
    **dict.fromkeys(_TIMING_ITEM_TYPES, _preflight_timing_item),
    "function_call": _preflight_function_call, "function_call_output": _preflight_function_call_output,
    "reasoning": _preflight_encrypted, "compaction": _preflight_encrypted, "message": _preflight_message,
    **dict.fromkeys(
        ("video_metadata_call", "video_read_call", "video_metadata_call_output", "video_read_call_output"),
        _preflight_video_item,
    ),
}


def _preflight_codex_input_items(
    raw_items: Any, *, drop_replay_item_ids: bool = False, sanitize_harmony_tokens: bool = False,
    persistent: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        raise ValueError("Codex Responses input must be a list of input items.")
    sanitize_text = _neutralize_harmony_tokens if sanitize_harmony_tokens else (lambda text: text)
    ctx = _PreflightCtx(sanitize_text, sanitize_harmony_tokens, drop_replay_item_ids, set(), persistent)
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(f"Codex Responses input[{idx}] must be an object.")
        item_type = item.get("type")
        handler = _PREFLIGHT_ITEM_HANDLERS.get(item_type) if isinstance(item_type, str) else None
        normalized_item = (handler or _preflight_role_message)(item, idx, ctx)
        if normalized_item is not None:
            normalized.append(normalized_item)
    return normalized


def _preflight_tool(tool: Any, idx: int) -> dict[str, Any]:
    if not isinstance(tool, dict):
        raise ValueError(f"Codex Responses tools[{idx}] must be an object.")
    tool_type = tool.get("type")
    if tool_type in _RESPONSES_BUILTIN_TOOL_TYPES or tool_type == "video_read":  # built-ins: no name/parameters
        return dict(tool)
    if tool_type == "namespace":
        return _preflight_namespace_tool(tool, idx)
    if tool_type != "function":
        raise ValueError(f"Codex Responses tools[{idx}] has unsupported type {tool.get('type')!r}.")
    name, parameters = tool.get("name"), tool.get("parameters")
    for ok, what in ((_nonblank(name), "a valid name"), (isinstance(parameters, dict), "valid parameters")):
        if not ok:
            raise ValueError(f"Codex Responses tools[{idx}] is missing {what}.")
    return {
        "type": "function", "name": name.strip(), "description": _str_or_empty(tool.get("description", "")),
        "strict": bool(tool.get("strict", False)), "parameters": parameters,
    }


def _preflight_namespace_tool(tool: dict[str, Any], idx: int) -> dict[str, Any]:
    name, members = tool.get("name"), tool.get("tools")
    if not is_namespace_name(name) or not isinstance(members, list) or not members:
        raise ValueError(f"Codex Responses tools[{idx}] has an invalid namespace definition.")
    valid = []
    names = set()
    for member in members:
        if (not isinstance(member, dict) or member.get("type") != "function"
                or not is_namespace_name(member.get("name")) or member.get("defer_loading")
                or member["name"] in names):
            raise ValueError(f"Codex Responses tools[{idx}] has an invalid namespace member.")
        names.add(member["name"])
        valid.append(_preflight_tool(member, idx))
    return {"type": "namespace", "name": name, "description": _str_or_empty(tool.get("description")), "tools": valid}


# Optional scalar request fields, in wire order: (key, accept(value), coerce). Values
# failing ``accept`` are silently dropped.
_PREFLIGHT_OPTIONAL_FIELDS: tuple[tuple[str, Callable[[Any], bool], Optional[Callable[[Any], Any]]], ...] = (
    ("reasoning", lambda v: isinstance(v, dict), None),
    ("include", lambda v: isinstance(v, list), None),
    ("service_tier", _nonblank, str.strip),
    # Responses text controls (verbosity, structured-output format).
    ("text", lambda v: isinstance(v, dict) and bool(v), None),
    ("max_output_tokens", lambda v: isinstance(v, (int, float)) and v > 0, int),
    ("timeout", lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < float("inf"), float),
    ("temperature", lambda v: isinstance(v, (int, float)), float),
    # Cache routing/retention and tool-dispatch hints pass through as-is.
    *(
        (key, lambda v: v is not None, None)
        for key in ("tool_choice", "parallel_tool_calls", "prompt_cache_key", "prompt_cache_retention")
    ),
    # Native compaction directive; eligibility is resolved in agent/compaction/modes/native.py.
    ("context_management", lambda v: isinstance(v, list) and bool(v), None),
)

_PREFLIGHT_ALLOWED_KEYS = {
    "model", "instructions", "input", "tools", "store", "extra_headers", "extra_body",
    *(key for key, _, _ in _PREFLIGHT_OPTIONAL_FIELDS),
}


def _optional_dict(api_kwargs: dict[str, Any], key: str) -> Optional[dict[str, Any]]:
    value = api_kwargs.get(key)
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"Codex Responses request '{key}' must be an object.")
    return value


_DEVELOPER_INSTRUCTIONS_MODEL_RE = re.compile(
    r"(?:^|[/:.])gpt-(?:6\.(?:[2-9]|[1-9]\d+)|[7-9]|[1-9]\d+)(?:[-.]|$)"
)


def _uses_developer_instructions(model: Any, *, is_xai_responses: bool = False) -> bool:
    if is_xai_responses:
        return False
    return bool(_DEVELOPER_INSTRUCTIONS_MODEL_RE.search(str(model or "").strip().lower()))


def _prepend_developer_instructions(input_items: list[dict[str, Any]], instructions: str) -> list[dict[str, Any]]:
    # Native compaction drops items placed before a replayed compaction checkpoint.
    insert_at = 0
    while (
        insert_at < len(input_items)
        and isinstance(input_items[insert_at], dict)
        and input_items[insert_at].get("type") == "compaction"
    ):
        insert_at += 1
    dev_item = {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": instructions}]}
    return [*input_items[:insert_at], dev_item, *input_items[insert_at:]]


def apply_developer_instructions_if_needed(
    kwargs: dict[str, Any], model: Any, *, is_xai_responses: bool = False,
    system_prompt: Optional[str] = None, keep_instructions: bool = False,
) -> None:
    # GPT-6.2+ appends top-level instructions after input and bills them uncached on every step.
    if not _uses_developer_instructions(model, is_xai_responses=is_xai_responses):
        return
    instructions = kwargs.get("instructions") if keep_instructions else kwargs.pop("instructions", None)
    prompt_text = system_prompt if system_prompt is not None else instructions
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        return
    input_items = kwargs.get("input")
    if not isinstance(input_items, list):
        return
    has_developer = any(
        isinstance(item, dict) and item.get("type") in (None, "message") and item.get("role") == "developer"
        for item in input_items
    )
    if not has_developer:
        kwargs["input"] = _prepend_developer_instructions(input_items, prompt_text)


def extract_developer_prompt(items: Any) -> Optional[str]:
    """Text of the leading ``developer`` input item (past any leading compaction checkpoints), or None."""
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict):
            return None
        if item.get("type") == "compaction":
            continue
        if item.get("role") != "developer":
            return None
        content = item.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
        return None
    return None


def _preflight_codex_api_kwargs(
    api_kwargs: Any, *, allow_stream: bool = False, drop_replay_item_ids: bool = False,
    sanitize_harmony_tokens: bool = False,
) -> dict[str, Any]:
    if not isinstance(api_kwargs, dict):
        raise ValueError("Codex Responses request must be a dict.")
    raw_input = api_kwargs.get("input")
    has_developer_message = isinstance(raw_input, list) and any(
        isinstance(item, dict) and item.get("type") in (None, "message") and item.get("role") == "developer"
        for item in raw_input
    )
    required_keys = ("model", "input") if has_developer_message else ("model", "instructions", "input")
    if missing := sorted(key for key in required_keys if key not in api_kwargs):
        raise ValueError(f"Codex Responses request missing required field(s): {', '.join(missing)}.")
    model = api_kwargs.get("model")
    if not _nonblank(model):
        raise ValueError("Codex Responses request 'model' must be a non-empty string.")
    from agent.reasoning_effort import is_gpt63_astra_model
    # Timing items survive only on a Persistent request that also declares the hosted clock (Astra-only).
    persistent = (
        is_persistent_reasoning_request(api_kwargs) and is_gpt63_astra_model(model)
        and any(isinstance(t, dict) and t.get("type") == "clock" for t in _as_list(api_kwargs.get("tools")))
    )
    input_items = _preflight_codex_input_items(
        raw_input, drop_replay_item_ids=drop_replay_item_ids, sanitize_harmony_tokens=sanitize_harmony_tokens,
        persistent=persistent,
    )
    normalized: dict[str, Any] = {"model": model.strip()}
    raw_instructions = _str_or_empty(api_kwargs.get("instructions")).strip()
    if raw_instructions or not has_developer_message:
        instructions = raw_instructions or DEFAULT_AGENT_IDENTITY
        if sanitize_harmony_tokens:
            instructions = _neutralize_harmony_tokens(instructions)
        normalized["instructions"] = instructions
    normalized["input"] = input_items
    normalized["store"] = False
    tools = api_kwargs.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ValueError("Codex Responses request 'tools' must be a list when provided.")
        normalized_tools = [_preflight_tool(tool, idx) for idx, tool in enumerate(tools)]
        normalized["tools"] = _neutralize_harmony_structure(normalized_tools) if sanitize_harmony_tokens else normalized_tools
    if api_kwargs.get("store", False) is not False:
        raise ValueError("Codex Responses contract requires 'store' to be false.")
    for key, accept, coerce in _PREFLIGHT_OPTIONAL_FIELDS:
        value = api_kwargs.get(key)
        if accept(value):
            normalized[key] = coerce(value) if coerce else value
    extra_headers = _optional_dict(api_kwargs, "extra_headers") or {}
    if not all(_nonblank(key) for key in extra_headers):
        raise ValueError("Codex Responses request 'extra_headers' keys must be non-empty strings.")
    normalized_headers = {key.strip(): str(value) for key, value in extra_headers.items() if value is not None}
    if normalized_headers:
        normalized["extra_headers"] = normalized_headers
    # extra_body is verbatim: xAI carries ``prompt_cache_key`` as a body-level
    # field, and the SDK serializes extra_body without per-field checks.
    extra_body = _optional_dict(api_kwargs, "extra_body")
    if extra_body:
        normalized["extra_body"] = dict(extra_body)
    stream = api_kwargs.get("stream")
    if not allow_stream and "stream" in api_kwargs:
        raise ValueError("Codex Responses stream flag is only allowed in fallback streaming requests.")
    if allow_stream and stream is not None:
        if stream is not True:
            raise ValueError("Codex Responses 'stream' must be true when set.")
        normalized["stream"] = True
    # Defense-in-depth slash-enum strip for xAI (rejects ``Qwen/Qwen3.5`` enum values);
    # gated on the model name because native Codex accepts slashes.
    is_xai_model = str(api_kwargs.get("model") or "").lower().startswith(("grok-", "x-ai/grok-"))
    if is_xai_model and normalized.get("tools"):
        try:
            from tools.schema_sanitizer import strip_slash_enum
            normalized["tools"], _ = strip_slash_enum(normalized["tools"])
        except Exception:
            pass  # Best-effort — the caller-level sanitization should have handled it
    allowed_keys = _PREFLIGHT_ALLOWED_KEYS | ({"stream"} if allow_stream else set())
    if unexpected := sorted(key for key in api_kwargs if key not in allowed_keys):
        raise ValueError(f"Codex Responses request has unsupported field(s): {', '.join(unexpected)}.")
    return normalized


# --- Response extraction helpers ----------------------------------------------

def _text_chunks(parts: Any, types: Optional[set] = None) -> list[str]:
    """Non-empty ``.text`` of each part (optionally filtered by ``.type``); [] if not a list."""
    selected = [part for part in _as_list(parts) if types is None or getattr(part, "type", None) in types]
    return [text for text in (getattr(part, "text", None) for part in selected) if _nonempty_str(text)]


def _responses_message_parts(item: Any) -> list[dict[str, str]]:
    """Assistant text from a Responses message output item. A ``refusal`` part carries the
    model's explanation in ``refusal`` instead of ``text``; it is message text too, otherwise a
    refusal-only turn reads as an empty response (sibling of chat_completions ``message.refusal``)."""
    parts = []
    for part in _as_list(_field(item, "content")):
        ptype = _field(part, "type")
        text = _field(part, "refusal") if ptype == "refusal" else (_field(part, "text") if ptype in _OUTPUT_TEXT_TYPES else None)
        if isinstance(text, str):
            parts.append({"type": "output_text", "text": strip_citation_markers(text)})
    return parts


def _extract_responses_reasoning_text(item: Any) -> str:
    """Compact reasoning text from a Responses reasoning item (summary, else ``text``)."""
    chunks = _text_chunks(getattr(item, "summary", None))
    text = getattr(item, "text", None)
    return "\n".join(chunks).strip() if chunks else (text.strip() if isinstance(text, str) else "")


def _format_responses_error(error_obj: Any, response_status: str) -> str:
    """``"<code>: <message>"`` for a ``response.error`` payload (dict or object), else whichever
    is present, else ``str(error_obj)``, else a status-based default."""
    def field(name: str) -> str:
        value = _field(error_obj, name)
        return str(value).strip() if isinstance(value, str) or value else ""
    code_str, message_str = field("code"), field("message")
    if code_str and message_str:
        return f"{code_str}: {message_str}"
    return message_str or code_str or (str(error_obj) if error_obj else f"Responses API returned status '{response_status}'")


# --- Full response normalization ----------------------------------------------

def _response_tool_call(
    item: Any, item_type: str, index: int, bindings: NamespaceBindings | None = None,
) -> SimpleNamespace:
    """Build a chat-style tool_call from a ``function_call``/``custom_tool_call`` item."""
    if item_type != "function_call" and getattr(item, "namespace", None):
        raise ValueError("Unsupported Responses namespace custom tool call")
    fn_name = response_local_name(item, bindings)
    arguments = getattr(item, "arguments" if item_type == "function_call" else "input", "{}")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    raw_item_id = getattr(item, "id", None)
    call_id = _resolve_call_id(getattr(item, "call_id", None), raw_item_id, fn_name, arguments, index, canonicalize_fc=False)
    fc_id = _derive_responses_function_call_id(call_id, raw_item_id if isinstance(raw_item_id, str) else None)
    return SimpleNamespace(
        id=call_id, call_id=call_id, response_item_id=fc_id, type="function",
        function=SimpleNamespace(name=fn_name, arguments=arguments),
        _responses_namespace=response_namespace_identity(item),
    )


def _capture_encrypted_item(
    item: Any, item_type: str, issuer_kind: Optional[str], issuer_model: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """``{type, encrypted_content[, _issuer_kind, _issuer_model]}`` for replay, or None without a blob. Reasoning
    items also carry ``id`` + ``summary`` (required by the API on replay); transient ``rs_tmp_`` skip."""
    encrypted = getattr(item, "encrypted_content", None)
    if not _nonempty_str(encrypted):
        return None
    raw_item: dict[str, Any] = {"type": item_type, "encrypted_content": encrypted}
    if item_type == "compaction" and not is_usable_checkpoint(raw_item):
        return None
    if issuer_kind:
        raw_item["_issuer_kind"] = issuer_kind
    if issuer_model:
        raw_item["_issuer_model"] = issuer_model
    if item_type != "reasoning":
        return raw_item
    item_id = getattr(item, "id", None)
    if isinstance(item_id, str) and item_id.startswith("rs_tmp_"):
        logger.debug("Skipping transient Codex reasoning item during normalization: %s", item_id)
        return None
    if _nonempty_str(item_id):
        raw_item["id"] = item_id
    summary = getattr(item, "summary", None)
    if isinstance(summary, list):
        texts = (getattr(part, "text", None) for part in summary)
        raw_item["summary"] = [{"type": "summary_text", "text": text} for text in texts if isinstance(text, str)]
    return raw_item


class _OutputScan:
    """Accumulated view of one Responses ``output`` list (phase 1 of normalization)."""

    def __init__(self, response_status: Optional[str], bindings: NamespaceBindings | None) -> None:
        self.namespace_bindings = bindings
        self.response_status = response_status
        self.content_parts, self.reasoning_parts, self.tool_calls = [], [], []
        self.reasoning_items_raw, self.message_items_raw, self.timing_items_raw = [], [], []
        self.has_incomplete_items = response_status in _INCOMPLETE_STATUSES
        self.saw_streaming_or_item_incomplete = response_status in {"queued", "in_progress"}
        self.saw_commentary_phase = self.saw_final_answer_phase = self.saw_reasoning_item = False

    def scan(self, output: list[Any], issuer_kind: Optional[str], issuer_model: Optional[str] = None) -> None:
        for output_index, item in enumerate(output):
            item_type = getattr(item, "type", None)
            item_status = _lower_or_none(getattr(item, "status", None))
            if item_type in _CLIENT_VIDEO_CALL_TYPES:
                self._video_call(item, output_index)
                continue
            if (item_status in _INCOMPLETE_STATUSES and item_type not in _SERVER_SIDE_TOOL_CALL_TYPES
                    and item_type not in _TIMING_ITEM_TYPES):
                self.has_incomplete_items = True
                self.saw_streaming_or_item_incomplete = True
            if item_type == "message":
                self._message(item, item_status, output_index)
            elif item_type in _TIMING_ITEM_TYPES:
                self._timing(item, item_type, output_index, issuer_kind, issuer_model)
            elif item_type in {"reasoning", "compaction"}:
                if item_type == "reasoning":
                    self.saw_reasoning_item = True
                    reasoning_text = _extract_responses_reasoning_text(item)
                    if reasoning_text:
                        self.reasoning_parts.append(reasoning_text)
                # Compaction checkpoints ride the codex_reasoning_items sidecar (persistence,
                # replay, cross-issuer guard and kill switch for free).
                raw_item = _capture_encrypted_item(item, item_type, issuer_kind, issuer_model)
                if raw_item is not None:
                    raw_item["_codex_output_index"] = output_index
                    self.reasoning_items_raw.append(raw_item)
                    if item_type == "compaction":
                        logger.info(
                            "Native Responses compaction item captured (%d chars encrypted).", len(raw_item["encrypted_content"]),
                        )
            elif item_type == "custom_tool_call" or (item_type == "function_call" and item_status not in _INCOMPLETE_STATUSES):
                self._append_function_call(item, item_type, output_index)

    def _append_function_call(self, item: Any, item_type: str, output_index: int) -> None:
        if getattr(item, "namespace", None) and self.response_status != "completed":
            raise ValueError("Responses namespace call requires a completed response")
        call = _response_tool_call(item, item_type, len(self.tool_calls), self.namespace_bindings)
        if self.namespace_bindings is not None and (
            call.id in self.namespace_bindings.history_call_ids or any(tc.id == call.id for tc in self.tool_calls)
        ):
            raise ValueError("Duplicate or replayed Responses namespace call ID")
        call._codex_output_index = output_index
        self.tool_calls.append(call)

    def _timing(
        self, item: Any, item_type: str, output_index: int, issuer_kind: Optional[str], issuer_model: Optional[str],
    ) -> None:
        """Persistent timing item → ``codex_reasoning_items`` sidecar (persisted, replayed in order for the
        unfinished turn by ``_replay_timing_items``). Unstamped items cannot be scoped, so they are not kept."""
        if not (issuer_kind and issuer_model):
            return
        raw: dict[str, Any] = {"type": item_type}
        for key in _TIMING_ITEM_FIELDS[item_type]:
            value = _field(item, key)
            if isinstance(value, str) and value:
                raw[key] = value
        raw.update(_issuer_kind=issuer_kind, _issuer_model=issuer_model, _codex_output_index=output_index)
        self.timing_items_raw.append(raw)

    def _video_call(self, item: Any, output_index: int) -> None:
        """Client ``video_read`` request → a Hermes call to the reserved ``video_read`` tool (served locally)."""
        from agent.transports.video_read import VIDEO_READ_TOOL, tool_call_from_item
        call_id, arguments = tool_call_from_item(item)
        if not call_id:
            return
        self.tool_calls.append(SimpleNamespace(
            id=call_id, call_id=call_id, response_item_id=_derive_responses_function_call_id(call_id), type="function",
            function=SimpleNamespace(name=VIDEO_READ_TOOL, arguments=arguments), _codex_output_index=output_index,
        ))

    def _message(self, item: Any, item_status: Optional[str], output_index: int) -> None:
        normalized_phase = _lower_or_none(getattr(item, "phase", None))
        is_commentary_phase = normalized_phase in {"commentary", "analysis"}
        self.saw_commentary_phase = self.saw_commentary_phase or is_commentary_phase
        self.saw_final_answer_phase = self.saw_final_answer_phase or normalized_phase in {"final_answer", "final"}
        parts = _responses_message_parts(item)
        if not any(part["text"] for part in parts):
            return
        # commentary/analysis text is mid-turn narration, never the final answer: route it
        # to the reasoning channel; the exact item is still preserved for replay/cache.
        if message_text := "".join(part["text"] for part in parts).strip():
            (self.reasoning_parts if is_commentary_phase else self.content_parts).append(message_text)
        item_id = getattr(item, "id", None)
        raw = _message_item(
            parts, status=_normalize_responses_message_status(item_status),
            item_id=item_id if isinstance(item_id, str) else None, phase=normalized_phase,
        )
        raw["_codex_output_index"] = output_index
        self.message_items_raw.append(raw)


def _untrusted_completed_issuers() -> frozenset:
    """Issuer kinds whose reasoning-only ``completed`` status is not final (once per normalized response)."""
    from providers import list_providers

    declared = (p.responses_issuer_kind for p in list_providers()
                if p.responses_issuer_kind and not p.responses_trusts_completed_status)
    return frozenset({"codex_backend", "xai_responses", *declared})


def _normalize_codex_response(
    response: Any, *, issuer_kind: Optional[str] = None, issuer_model: Optional[str] = None,
    recover_leaked_tool_call: bool = True, namespace_bindings: NamespaceBindings | None = None,
) -> tuple[Any, str]:
    """Normalize a Responses API object to ``(assistant_message, finish_reason)``.
    ``issuer_kind`` / ``issuer_model`` are stamped onto captured reasoning items for provenance replay drops.
    ``recover_leaked_tool_call=False`` is for callers with no continuation (aux): tool-call-shaped text is
    then kept as ordinary content and judged by the same phase/completion gates as any other answer."""
    response_status = _lower_or_none(getattr(response, "status", None))
    incomplete_reason = str(_field(getattr(response, "incomplete_details", None), "reason", "") or "").strip().lower()
    response_incomplete_content_filter = response_status == "incomplete" and incomplete_reason == "content_filter"
    deadline_exceeded = response_status == "incomplete" and incomplete_reason == REASONING_DEADLINE_EXCEEDED
    output = getattr(response, "output", None)
    if not isinstance(output, list) or not output:
        # Codex can deliver the whole answer via stream events with an empty output.
        out_text = getattr(response, "output_text", None)
        if isinstance(out_text, str) and out_text.strip():
            msg = "Codex response has empty output but output_text is present (%d chars); synthesizing output item."
            logger.debug(msg, len(out_text))
            content: list[Any] = [SimpleNamespace(type="output_text", text=out_text)]
        elif response_incomplete_content_filter or deadline_exceeded:
            # Provider safety block / expired Persistent deadline, not a partial answer to continue.
            content = []
        else:
            raise RuntimeError("Responses API returned no output items")
        response.output = output = [
            SimpleNamespace(type="message", role="assistant", status="completed", content=content),
        ]
    if response_status in {"failed", "cancelled"}:
        raise RuntimeError(_format_responses_error(getattr(response, "error", None), response_status))
    scan = _OutputScan(response_status, namespace_bindings)
    scan.scan(output, issuer_kind, issuer_model)
    tool_calls, reasoning_parts = scan.tool_calls, scan.reasoning_parts
    final_text = "\n\n".join(scan.content_parts).strip()
    if not final_text and (scan.saw_final_answer_phase or not scan.saw_commentary_phase):
        out_text = getattr(response, "output_text", "")
        final_text = strip_citation_markers(out_text).strip() if isinstance(out_text, str) else final_text
    # Tool-call leak recovery: gpt-5.x sometimes emits the intended ``function_call`` as plain Harmony text
    # (``to=functions.foo {json}``) or Codex-CLI shell JSON (``{"cmd": ...}``). Treat as incomplete so the
    # continuation re-elicits a real call; clear the garbage.
    leaked_tool_call_text = bool(
        recover_leaked_tool_call and final_text and not tool_calls and _leaked_tool_call_text(final_text)
    )
    if leaked_tool_call_text:
        logger.warning(
            "Codex response contains leaked tool-call text in assistant content (no structured function_call "
            "items). Treating as incomplete so the continuation path can re-elicit a proper tool call. "
            "Leaked snippet: %r", final_text[:300],
        )
        final_text = ""
    # xAI grok-4.x sometimes puts the final answer inside the reasoning item after a ``<response>`` delimiter; without
    # salvage the reasoning-only rule marks the turn incomplete and every continuation is byte-identical. Promote the tail.
    if issuer_kind == "xai_responses" and not final_text and not tool_calls and reasoning_parts:
        joined_reasoning = "\n\n".join(reasoning_parts)
        marker = joined_reasoning.rfind("<response>")
        salvaged = joined_reasoning[marker + len("<response>"):].split("</response>", 1)[0].strip() if marker != -1 else ""
        if salvaged:
            logger.warning(
                "xAI response delivered its final answer inside the reasoning channel "
                "(<response> delimiter); promoting %d chars to assistant content.", len(salvaged),
            )
            final_text = salvaged
            reasoning_prefix = joined_reasoning[:marker].strip()
            reasoning_parts = [reasoning_prefix] if reasoning_prefix else []
    assistant_message = SimpleNamespace(
        content=final_text, tool_calls=tool_calls,
        reasoning="\n\n".join(reasoning_parts).strip() if reasoning_parts else None,
        reasoning_content=None, reasoning_details=None,
        codex_reasoning_items=[*scan.reasoning_items_raw, *scan.timing_items_raw] or None,
        # Leaked text must not be replayed as a completed assistant message on the continuation.
        codex_message_items=None if leaked_tool_call_text else (scan.message_items_raw or None),
    )
    # Reasoning-only: for Codex/xAI (and endpoints declaring ``responses_trusts_completed_status=False``),
    # status=completed means "still thinking" → incomplete so the continuation retries. Other backends trust
    # response.status — forcing incomplete there stalls for minutes on a final state.
    reasoning_only = (scan.reasoning_items_raw or reasoning_parts or scan.saw_reasoning_item) and not final_text
    trusted_final = (
        response_status == "completed" and issuer_kind not in _untrusted_completed_issuers()
    )
    if deadline_exceeded:
        # Terminal: a continuation (even with "24h" again) cannot renew the cutoff, and a tool result sent
        # after it 400s. Any calls in this response are not executed; partial text/reasoning is kept.
        if tool_calls:
            logger.warning("Persistent deadline exceeded; not executing %d tool call(s) from the final response.", len(tool_calls))
            assistant_message.tool_calls = []
        finish_reason = REASONING_DEADLINE_EXCEEDED
    elif tool_calls:
        finish_reason = "tool_calls"
    elif response_incomplete_content_filter:
        finish_reason = "content_filter"
    elif (
        leaked_tool_call_text
        or scan.saw_streaming_or_item_incomplete
        or ((scan.has_incomplete_items or scan.saw_commentary_phase) and not scan.saw_final_answer_phase)
        or (reasoning_only and not trusted_final)
    ):
        finish_reason = "incomplete"
    else:
        finish_reason = "stop"
    return assistant_message, finish_reason