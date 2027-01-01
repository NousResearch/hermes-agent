"""Display a stamped image turn in a transcript while preserving its model-facing content."""

from __future__ import annotations

import re
from typing import Any

from session_rules.turns import (
    TYPED_ASK, _AUTO_LOAD_HEADER_RE, _IMAGE_PART_TYPES, _display_metadata_str, describe_skill_invocation, flatten_message_text,
)

# The prompt a scheduled job was created with, kept inside ``display_metadata`` of its run's first row, whose
# content wraps it in the scheduler's instructions, skills and script output.
JOB_PROMPT = "job_prompt"

# The placeholder turns._image_marker writes in place of each image in a flattened row.
_IMAGE_MARKER_LINE_RE = re.compile(r"\[screenshot(?: detail=(?:low|high|auto))?\]")


def typed_ask_view(message: Any) -> dict[str, Any] | None:
    """Return a display copy of a stamped user row, or None when the stamp does not apply.

    The turn records its ask before appending recalled memory, plugin context and gateway notes.
    Keep the parts up to that boundary, including the images following the last line of the ask.
    A TUI submit-time row can store different text from its stamp. Show the stamp in that case.
    """
    ask = _display_metadata_str(message, TYPED_ASK)
    if ask is None or message.get("role") != "user":
        return None

    content = message.get("content")
    if isinstance(content, str):
        shown = _lines_through_ask(content, ask)
    elif isinstance(content, list):
        shown = _parts_through_ask(content, ask)
    else:
        shown = None
    return {**message, "content": ask if shown is None else shown}


# What a skill command sent, past its opening words: a prompt that only quotes those is the user's own text.
_SENT_SKILL_RE = re.compile(
    r'\[IMPORTANT: The user has invoked the "[^"]+" skill'
    r"(?:, indicating they want you to follow its instructions\. The full skill content is loaded below\.\]"
    r"(?=.*(?:\n\[Skill directory: |\nThe user has provided the following instruction alongside the skill invocation: ))"
    r"| bundle, loading \d+ skills together\. [^\n]*\](?=.*\nSkills loaded: ))", re.DOTALL)
# What can stand ahead of it: the description of an attached image, or a channel's auto-loaded skill.
_AHEAD_OF_SKILL_RE = re.compile(r"\[The user (?:sent|attached) an image|" + _AUTO_LOAD_HEADER_RE.pattern)


def typed_text(text: str) -> str:
    """*text* of a sent turn as the user typed it, line breaks kept, for a composer to edit and send again:
    ``/plan add a cache``, not the prompt (or the whole skill file) that command sent in its place."""
    sent = _SENT_SKILL_RE.search(text) if text.startswith("[") else None
    if sent and (sent.start() == 0 or _AHEAD_OF_SKILL_RE.match(text)):
        text = text[sent.start():]
    elif text.startswith("[IMPORTANT: ") and not _AUTO_LOAD_HEADER_RE.match(text):
        return text
    return describe_skill_invocation(text, separator=" ", one_line=False) or text


def job_prompt_view(message: Any) -> dict[str, Any] | None:
    """A display copy of a scheduled run's first row showing the job's own prompt, None for any other row."""
    prompt = _display_metadata_str(message, JOB_PROMPT)
    return {**message, "content": prompt} if prompt and message.get("role") == "user" else None


def job_prompt_replay(text: str, message: Any) -> str:
    """*text*, resent or edited from what ``job_prompt_view`` showed, back inside everything the run was given."""
    prompt = _display_metadata_str(message, JOB_PROMPT)
    content = message.get("content") if prompt else None
    if not prompt or not isinstance(content, str) or prompt not in content:
        return text
    before, _, after = content.rpartition(prompt)
    return before + text + after


def _parts_through_ask(parts: list[Any], ask: str) -> list[Any] | None:
    """Keep the original image parts when the leading text matches the stamp.

    A turn has few parts, so each prefix can use the same text projection that produced the stamp.
    """
    for end in range(len(parts) + 1):
        if flatten_message_text(parts[:end]) == ask:
            while end < len(parts) and isinstance(parts[end], dict) and parts[end].get("type") in _IMAGE_PART_TYPES:
                end += 1
            return parts[:end]
    return None


def _lines_through_ask(text: str, ask: str) -> str | None:
    """Match the stamped lines in a flattened row, keeping image markers between or after them."""
    lines = text.split("\n")
    wanted_lines = ask.split("\n") if ask else []
    end = 0
    for wanted in wanted_lines:
        while end < len(lines) and lines[end] != wanted:
            if not _IMAGE_MARKER_LINE_RE.fullmatch(lines[end]):
                return None
            end += 1
        if end == len(lines):
            return None
        end += 1
    while end < len(lines) and _IMAGE_MARKER_LINE_RE.fullmatch(lines[end]):
        end += 1
    return "\n".join(lines[:end])
