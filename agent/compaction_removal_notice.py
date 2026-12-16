"""Describe content removed by a lean compaction, using only region metadata."""

import re
from typing import Any

from agent.media_input import AUDIO_PART_TYPES, video_group_path
from session_rules.turns import _content_text_for_contains

_NOTICE_LINE_RE = re.compile(r"(?m)^Removed from context: .*(?:\n|$)")
_TEXT_PART_TYPES = frozenset({"text", "input_text"})
_REASONING_KEYS = ("reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items")
_TOOL_STUB_PREFIXES = ("[Duplicate tool output", "[Tool output archived")
_MEDIA_OMITTED_PREFIXES = ("[audio omitted:", "[video omitted:")


def _media_kinds(parts: Any) -> tuple[bool, bool]:
    """Return ``(has_standalone_images, has_audio_or_video)``; video frames count as video, not images."""
    from agent.context_compressor import _is_image_part

    if not isinstance(parts, list):
        return False, False
    images = audio_video = in_video = False
    for part in parts:
        if video_group_path(part) is not None:
            audio_video = in_video = True
        elif isinstance(part, str) or (isinstance(part, dict) and part.get("type") in _TEXT_PART_TYPES):
            in_video = False
        elif isinstance(part, dict) and part.get("type") in AUDIO_PART_TYPES:
            audio_video = True
        elif not in_video and _is_image_part(part):
            images = True
    return images, audio_video


def _is_removed_tool_output(content: Any) -> bool:
    """True for a tool row that is already a prune/archive stub or an unpruned body compaction will stub out."""
    from agent.context_compressor import (
        _PRUNE_MIN_CHARS, _PRUNED_TOOL_PLACEHOLDER, _is_demotable_text, _is_summary_stub,
    )

    if not isinstance(content, str):
        return False
    if content.startswith(_MEDIA_OMITTED_PREFIXES) or content.startswith("[screenshot removed"):
        return False
    if content == _PRUNED_TOOL_PLACEHOLDER or _is_summary_stub(content) or content.startswith(_TOOL_STUB_PREFIXES):
        return True
    return _is_demotable_text(content, _PRUNE_MIN_CHARS)


def build_removal_notice(turns: list[dict[str, Any]], tail_mode: str) -> str:
    """One bounded sentence; omit it when none of the named content classes occurred."""
    from agent.context_compressor import _collect_ghosted_skill_names, _tool_result_parts

    if tail_mode != "lean":
        return ""
    tools = reasoning = images = audio_video = False
    skills = bool(_collect_ghosted_skill_names(turns))
    for msg in turns:
        content = msg.get("content")
        parts = _tool_result_parts(content)
        text = _content_text_for_contains(parts)
        role = msg.get("role")
        if role == "tool":
            tools |= _is_removed_tool_output(content)
        elif role == "assistant":
            reasoning |= any(msg.get(key) for key in _REASONING_KEYS)
        has_img, has_av = _media_kinds(parts)
        images |= (has_img or text.startswith("[screenshot removed")
                   or "[screenshot removed to save context]" in text
                   or "[Attached image — stripped after compression]" in text)
        audio_video |= has_av or any(marker in text for marker in _MEDIA_OMITTED_PREFIXES)
    classes = [label for present, label in (
        (tools, "older tool outputs replaced by stubs"),
        (reasoning, "reasoning"),
        (images, "older images"),
        (audio_video, "older audio/video"),
        (skills, "skill bodies replaced by reload markers"),
    ) if present]
    if not classes:
        return ""
    return ("\n\nRemoved from context: " + ", ".join(classes)
            + "; quoted user text records what was said, not verified fact.")


def with_removal_notice(summary: str, turns: list[dict[str, Any]], compressor: Any) -> str:
    """Replace a carried notice line (an echoed previous pass) with this pass's notice, so there is only ever one."""
    tail_mode = getattr(compressor, "tail_mode", "lean")
    if tail_mode != "lean":
        return summary
    return _NOTICE_LINE_RE.sub("", summary).rstrip("\n") + build_removal_notice(turns, tail_mode)
