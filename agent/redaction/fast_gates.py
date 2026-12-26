"""Fast O(n) pre-gate regexes and line-scoping helpers for agent.redact."""

from __future__ import annotations

import re

_TELEGRAM_GATE_RE = re.compile(r"(?<!\d)\d{8,}+:[-A-Za-z0-9_]{30,}")
_WEBHOOK_GATE_RE = re.compile(
    r"hooks\.slack|webhooks/|webhook\.office\.com|outlook\.office\.com|logic\.azure\.com|api\.powerplatform\.com",
    re.IGNORECASE,
)
_WEBHOOK_HOST_END = r"\.?(?::\d+)?/"  # trailing-dot FQDN and explicit port reach the same host
_WEBHOOK_URL_RE = re.compile(
    r"(https?://hooks\.slack(?:-gov)?\.com" + _WEBHOOK_HOST_END
    + r"workflows/[A-Z0-9]+/[A-Z0-9]+/\d+/)([A-Za-z0-9]{8,})"
    r"|(https?://hooks\.slack(?:-gov)?\.com" + _WEBHOOK_HOST_END
    + r"(?:services|workflows|triggers)/[A-Z0-9]+/[A-Z0-9]+/)(?!\d+/)([A-Za-z0-9]{8,})"
    r"|(https?://(?:canary\.|ptb\.|www\.)?discord(?:app)?\.com" + _WEBHOOK_HOST_END
    + r"api/(?:v\d+/)?webhooks/\d+/)([\w-]{8,})"
    r"|(https?://[A-Za-z0-9.-]*\.?(?:webhook\.office\.com" + _WEBHOOK_HOST_END
    + r"webhookb2|outlook\.office\.com" + _WEBHOOK_HOST_END + r"webhook)/)([\w@/%+=-]{8,})"
    r"|(https?://[A-Za-z0-9.-]+\.(?:logic\.azure\.com|api\.powerplatform\.com)" + _WEBHOOK_HOST_END
    + r"(?:[^\s?#\"'<>/]{1,128}/){0,8}workflows/[^\s?#\"'<>]{1,512}?\?"
    r"(?:[^\s#\"'<>]{0,1024}?&)?sig=)([A-Za-z0-9_%-]{8,})",
    re.IGNORECASE,
)
_CLI_SECRET_FLAG_FAST_RE = re.compile(
    r"(?:--|[-/])(?:api[-_]?key|access[-_]?token|auth[-_]?token|bearer[-_]?token|"
    r"client[-_]?secret|secret[-_]?key|private[-_]?key|signing[-_]?key|"
    r"password|passwd|passphrase|secret|token|apikey|pwd|credentials|auth|key)\b",
    re.IGNORECASE,
)
_CONNSTR_NEEDLES = ("accountkey", "sharedaccesskey", "sharedaccesssignature")
_CLI_LOGIN_NEEDLES = ("docker", "podman", "nerdctl")


def apply_only_on_matching_lines(text: str, needle: str, fn) -> str:
    """Apply ``fn`` only to lines containing ``needle`` when ``needle`` is rare in a large
    multi-line text. Preserves exact semantics for single-line patterns while turning an
    O(len(text)) scan into O(len(matching lines))."""
    if len(text) < 4096 or "\n" not in text:
        return fn(text)
    out: list[str] = []
    changed = False
    for line in text.splitlines(keepends=True):
        if needle in line:
            new_line = fn(line)
            if new_line != line:
                changed = True
            out.append(new_line)
        else:
            out.append(line)
    return "".join(out) if changed else text
