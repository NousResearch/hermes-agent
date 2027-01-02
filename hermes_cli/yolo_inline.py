"""``/yolo`` conveniences for the classic CLI, both on by default through ``approvals`` config.

``approvals.yolo_immediate`` -- a ``/yolo`` command typed while the agent is running is applied at once
instead of waiting in the input queue. The approval gate reads the session flag on every dangerous
command, so the running turn's next one already sees it.

``approvals.inline_yolo`` -- a composer submission that ENDS with ``/yolo!`` (``fix the build /yolo!``)
switches YOLO on for the session and sends the prompt without the gesture. A plain ``/yolo`` inside a
prompt is ordinary text, and so is a gesture that is quoted, in code or came from a paste: this bypasses
approvals, so anything ambiguous stays literal.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from hermes_cli.cli_loops_mixin import SubmittedPrompt

_GESTURE = re.compile(r"(?<=\s)/yolo!\Z", re.IGNORECASE)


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


def note_paste(cli, text: str) -> None:
    """Guard this draft even if edited. Keep only process-local hashes for history recall."""
    for line in text.splitlines():
        if "/yolo!" in line.lower():
            cli._yolo_paste_pending = True
            cli.__dict__.setdefault("_yolo_pasted_lines", set()).add(hash(line.strip()))


def apply_queued_yolo(cli, original) -> None:
    """Apply the composer's flag once, at the start of its own turn."""
    if isinstance(original, SubmittedPrompt) and original.yolo and not original.literal:
        cli._toggle_yolo(enabled=True)


def split_inline_yolo(text: str) -> tuple[bool, str]:
    """``(found, prompt_without_gesture)``; *text* comes back unchanged when ``found`` is False."""
    body = text.rstrip()
    match = _GESTURE.search(body)
    if not match:
        return False, text
    prompt = body[:match.start()].rstrip()
    words = prompt.split(maxsplit=1)
    # Nothing to send, or a ``!shell`` / ``/command`` line (``/path/to/file`` is a prompt).
    if not words or words[0].startswith("!") or (words[0].startswith("/") and "/" not in words[0][1:]):
        return False, text
    last_line = body.rsplit("\n", 1)[-1]
    # Quoted, indented or (possibly) inside code: an unbalanced fence or backtick means unsure.
    if last_line.startswith((">", "    ", "\t")) or body.count("`") % 2 or body.count("~~~") % 2:
        return False, text
    return True, prompt


def submit_composer_yolo(cli, text: str, raw: str | None = None) -> str:
    """Handle the gesture on a human composer submission (Enter or editor save); the only place it is read.

    Mid-turn with ``yolo_immediate`` YOLO turns on now and the prompt routes per ``busy_input_mode``.
    Otherwise the returned prompt is flagged ``yolo``: it waits in the local queue and turns YOLO on
    when it runs.
    """
    config = getattr(cli, "config", None)
    pasted = cli.__dict__.pop("_yolo_paste_pending", False)
    if not inline_yolo_enabled(config) or getattr(text, "literal", False):
        return text
    last = text.rstrip().rsplit("\n", 1)[-1].strip()
    if pasted and "/yolo!" in last.lower():
        cli.__dict__.setdefault("_yolo_pasted_lines", set()).add(hash(last))
    if hash(last) in cli.__dict__.get("_yolo_pasted_lines", ()):
        return text
    found, prompt = split_inline_yolo(raw if raw is not None else text)
    prompt = prompt.strip()
    if not found:
        return text
    submitted_at = getattr(text, "submitted_at", None)
    if cli._agent_running and yolo_immediate_enabled(config):
        cli._toggle_yolo(enabled=True)
        return SubmittedPrompt(prompt, submitted_at=submitted_at)
    return SubmittedPrompt(prompt, submitted_at=submitted_at, yolo=True)


def defers_yolo_command(cli, text: str) -> bool:
    """A mid-turn ``/yolo`` command that must wait in the queue (``yolo_immediate`` off)."""
    return (not yolo_immediate_enabled(getattr(cli, "config", None))
            and cli._busy_inline_command(text, False, ("yolo",)))
