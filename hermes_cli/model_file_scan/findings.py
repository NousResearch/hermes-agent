"""Result types for the model file scan, and the limits every surface has to state."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

from utils.text import sanitize_display_text

LIMITS = (
    "A scan with no warnings does not prove a model is safe. It reads files without running them "
    "and cannot tell whether the weights themselves were trained or altered to misbehave."
)

_EXCERPT_CHARS = 160


class Severity(IntEnum):
    NOTE = 0      # worth knowing; not a sign of tampering by itself
    WARNING = 1   # review before use
    DANGER = 2    # do not use until explained

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class Finding:
    severity: Severity
    check: str
    message: str
    excerpt: str = ""


@dataclass
class FileScan:
    """One file's findings, plus the checks that could not be made: a skipped check must never
    read as a passed one."""

    path: Path
    findings: list[Finding] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    claims: dict[str, str] = field(default_factory=dict)   # what the file says about itself, unverified
    templates: dict[str, str] = field(default_factory=dict)
    sha256: str | None = None
    source: str = ""          # publisher/repository, read from the folder names
    reference: str = ""       # outcome of comparing the template with the official one
    template_diff: list[str] = field(default_factory=list)

    def add(self, severity: Severity, check: str, message: str, excerpt: str = "") -> None:
        finding = Finding(severity, check, message, excerpt)
        if finding not in self.findings:
            self.findings.append(finding)

    @property
    def worst(self) -> Severity | None:
        return max((f.severity for f in self.findings), default=None)


def printable(text: str, limit: int = _EXCERPT_CHARS) -> str:
    """File-controlled text made safe to print on one line: no escape sequences, and hidden
    characters shown as code points instead of vanishing."""
    flat = " ".join(sanitize_display_text(text).split())
    shown = "".join(c if c.isprintable() else f"<U+{ord(c):04X}>" for c in flat)
    return shown if len(shown) <= limit else shown[: limit - 3] + "..."
