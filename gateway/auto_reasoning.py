"""Small, conservative per-turn reasoning promotion.

Hermes intentionally has no generic ``reasoning_effort: auto`` value.  The fleet
default stays low; this module only promotes an unpinned low-effort turn when the
user's message contains clear implementation/debugging/operations signals.
Explicit one-turn or API reasoning settings always win.
"""

from __future__ import annotations

import re
from typing import Any


_ACTION_RE = re.compile(
    r"\b(?:implement|write|build|create|refactor|debug|debugging|patch|migrate|deploy|compile|"
    r"run\s+tests?|test\s+suite|fix|audit|diagnos|trace|profile|benchmark|harden|integrat)\b",
    re.IGNORECASE,
)
_TECH_RE = re.compile(
    r"\b(?:code|script|bug|error|issue|config|configuration|database|db|schema|architecture|"
    r"production|repo|repository|git|pipeline|integration|api|gateway|security|performance|"
    r"sqlite|python|powershell|javascript|typescript|docker|kubernetes|migration|logs?)\b",
    re.IGNORECASE,
)
_ARTIFACT_RE = re.compile(
    r"```|(?:[A-Za-z]:[\\/]|/[^\s]+/)|\b[^\s]+\.(?:py|ps1|js|ts|yaml|yml|json|sql|db|toml)\b",
    re.IGNORECASE,
)


def _message_text(message: Any) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        parts: list[str] = []
        for item in message:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                value = item.get("text") or item.get("content")
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(parts)
    if isinstance(message, dict):
        value = message.get("text") or message.get("content")
        return value if isinstance(value, str) else ""
    return ""


def _looks_heavy(message: Any) -> tuple[bool, str]:
    text = _message_text(message).strip()
    if not text:
        return False, ""
    if _ARTIFACT_RE.search(text):
        return True, "code_or_artifact_marker"
    actions = len(_ACTION_RE.findall(text))
    tech = len(_TECH_RE.findall(text))
    if actions >= 1 and tech >= 1:
        return True, "implementation_or_operations_request"
    if actions >= 2:
        return True, "multi_step_action_request"
    if len(text) >= 1400 and tech >= 2:
        return True, "long_technical_request"
    return False, ""


def promote_if_heavy(
    reasoning_config: dict[str, Any] | None,
    message: Any,
    *,
    enabled: bool = True,
    explicit: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Return a high-effort config only for an unpinned low-effort heavy turn."""
    if not enabled or explicit or not isinstance(reasoning_config, dict):
        return reasoning_config, ""
    if reasoning_config.get("enabled") is False:
        return reasoning_config, ""
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    if effort not in {"minimal", "low"}:
        return reasoning_config, ""
    heavy, reason = _looks_heavy(message)
    if not heavy:
        return reasoning_config, ""
    promoted = dict(reasoning_config)
    promoted["enabled"] = True
    promoted["effort"] = "high"
    return promoted, reason
