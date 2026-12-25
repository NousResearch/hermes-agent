"""``/yolo`` conveniences for the classic CLI, both enabled by default through ``approvals`` config.

``approvals.yolo_immediate`` -- a ``/yolo`` typed while the agent is running is applied at once
instead of waiting in the input queue until the turn ends. The approval gate reads the session
flag on every dangerous command, so the running turn's very next command already sees it.

``approvals.inline_yolo`` -- a standalone ``/yolo`` token inside a prompt (``fix the build /yolo``)
switches YOLO ON for the session and is removed before the prompt reaches the model. It only turns
YOLO on (never toggles it off), so repeating it is harmless. Tokens inside backtick code spans or
fenced blocks, and words merely containing ``/yolo`` (``/yolo-mode``, ``a/yolo``), are ignored.
A message that is only ``/yolo`` stays the ordinary toggle command.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

_TOKEN = re.compile(r"(?<!\S)/yolo(?!\S)", re.IGNORECASE)
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.DOTALL)


def _flag(config: Optional[Mapping[str, Any]], key: str) -> bool:
    # Some input paths receive a partial config. Respect explicit opt-outs and
    # fail closed for malformed sections, but inherit omitted settings.
    section = config.get("approvals", {}) if isinstance(config, Mapping) else None
    if not isinstance(section, Mapping):
        return False
    if key not in section:
        from hermes_cli.config_defaults import DEFAULT_CONFIG
        return DEFAULT_CONFIG["approvals"][key] is True
    value = section[key]
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return value is True


def yolo_immediate_enabled(config: Optional[Mapping[str, Any]]) -> bool:
    """``approvals.yolo_immediate``: apply a mid-turn ``/yolo`` without queueing it."""
    return _flag(config, "yolo_immediate")


def inline_yolo_enabled(config: Optional[Mapping[str, Any]]) -> bool:
    """``approvals.inline_yolo``: honour a ``/yolo`` token written inside a prompt."""
    return _flag(config, "inline_yolo")


def extract_inline_yolo(text: str) -> tuple[bool, str]:
    """``(found, prompt_without_token)`` for a prompt carrying a standalone ``/yolo`` token.

    ``found`` is False (and *text* comes back unchanged) when there is no token outside code, or
    when nothing but ``/yolo`` tokens remain: that is the plain command, not a prompt.
    """
    if not isinstance(text, str) or "/yolo" not in text.lower():
        return False, text
    code_spans = [m.span() for m in _CODE.finditer(text)]

    def _in_code(pos: int) -> bool:
        return any(start <= pos < end for start, end in code_spans)

    hits = [m for m in _TOKEN.finditer(text) if not _in_code(m.start())]
    if not hits:
        return False, text
    pieces, last = [], 0
    for m in hits:
        pieces.append(text[last:m.start()])
        last = m.end()
    pieces.append(text[last:])
    # Join around each removed token: drop the horizontal gap it leaves, keep everything else
    # (indentation, double spaces and line breaks elsewhere in the prompt are the user's).
    remainder = pieces[0]
    for piece in pieces[1:]:
        left, right = remainder.rstrip(" \t"), piece.lstrip(" \t")
        joiner = " " if left and right and not left.endswith("\n") and not right.startswith("\n") else ""
        remainder = left + joiner + right
    remainder = remainder.strip()
    if not remainder or remainder.startswith(("!", "/")):
        return False, text
    return True, remainder

class ComposerPrompt(str):
    """Only explicit composer submissions may opt into session-wide approval bypass."""
