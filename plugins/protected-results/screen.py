"""Deterministic on-device release gate for one tool result (no model, no network).

``screen()`` returns a typed :class:`Screening`. Precedence: HOLD (images, unreadable or unsupported
payloads, screening failures) > REFUSE (a restricted field is present) > MASK (configured names and
email addresses become stable per-session aliases) > RELEASE (unchanged). ``reasons`` carry rule
labels and field names only, never matched values, so callers may log them.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

TAG = "[protected-results]"
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IMAGE_MARKERS = re.compile(r"data:image/|\biVBORw0KGgo|\b/9j/4AAQ|\bR0lGOD")
# C0 controls other than tab/newline/carriage return mean a binary or mis-decoded attachment.
_BINARY = re.compile(r"[\x00-\x08\x0b\x0e-\x1f]|\ufffd")


class Decision(str, Enum):
    RELEASE = "release"
    MASK = "mask"
    REFUSE = "refuse"
    HOLD = "hold"


@dataclass(frozen=True)
class Rules:
    names: tuple[str, ...] = ()
    restricted_fields: tuple[str, ...] = ()
    mask_emails: bool = True
    hold_images: bool = True

    @classmethod
    def from_settings(cls, get: Any) -> Rules:
        def _strs(value: Any) -> tuple[str, ...]:
            items = value if isinstance(value, (list, tuple)) else []
            return tuple(s.strip() for s in items if isinstance(s, str) and s.strip())
        return cls(names=_strs(get("names", [])), restricted_fields=_strs(get("restricted_fields", [])),
                   mask_emails=get("mask_emails", True) is not False, hold_images=get("hold_images", True) is not False)


@dataclass
class AliasBook:
    """Stable aliases for one session: the same value (any case) always gets the same token."""
    _by_value: dict[tuple[str, str], str] = field(default_factory=dict)
    _counts: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def alias(self, kind: str, value: str) -> str:
        key = (kind, " ".join(value.split()).casefold())
        with self._lock:
            if key not in self._by_value:
                self._counts[kind] = self._counts.get(kind, 0) + 1
                self._by_value[key] = f"[{kind}-{self._counts[kind]}]"
            return self._by_value[key]


@dataclass(frozen=True)
class Screening:
    decision: Decision
    text: str | None  # what the model receives; None = the original result, unchanged
    reasons: tuple[str, ...] = ()


def _held(reason: str) -> Screening:
    return Screening(Decision.HOLD, f"{TAG} Held on this device: {reason}. Nothing from this result was "
                     "sent to the model. Ask the user to review it locally if it is needed.", ("hold:" + reason,))


def _json_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield str(key)
            yield from _json_keys(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _json_keys(inner)


def _restricted_hits(text: str, fields: tuple[str, ...]) -> list[str]:
    if not fields:
        return []
    wanted = {f.casefold(): f for f in fields}
    hits: list[str] = []
    try:
        keys = {k.casefold() for k in _json_keys(json.loads(text))}
        hits = [wanted[k] for k in wanted if k in keys]
    except (ValueError, TypeError):
        pass
    for folded, original in wanted.items():
        line = re.compile(r"(?im)^[\s\"'*-]*" + re.escape(folded) + r"[\"']?\s*[:=]")
        if original not in hits and line.search(text):
            hits.append(original)
    return hits


def _mask(text: str, rules: Rules, book: AliasBook) -> tuple[str, list[str]]:
    reasons: list[str] = []
    for name in sorted(rules.names, key=len, reverse=True):  # longest first: "Ann Lee" before "Ann"
        pattern = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)", re.IGNORECASE)
        text, n = pattern.subn(lambda m: book.alias("PERSON", m.group(0)), text)
        if n and "mask:name" not in reasons:
            reasons.append("mask:name")
    if rules.mask_emails:
        text, n = _EMAIL.subn(lambda m: book.alias("EMAIL", m.group(0)), text)
        if n:
            reasons.append("mask:email")
    return text, reasons


def _as_text(result: Any, rules: Rules) -> str | Screening:
    """The result as screenable text, or a HOLD for formats the rules cannot read."""
    if isinstance(result, dict) and result.get("_multimodal") is True:
        parts = result.get("content") if isinstance(result.get("content"), list) else []
        if rules.hold_images and any(isinstance(p, dict) and p.get("type") != "text" for p in parts):
            return _held("image content")
        return "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
    if isinstance(result, (bytes, bytearray)):
        try:
            result = bytes(result).decode("utf-8")
        except UnicodeDecodeError:
            return _held("unreadable attachment")
    if not isinstance(result, str):
        return _held("unsupported result format")
    if _BINARY.search(result):
        return _held("unreadable attachment")
    if rules.hold_images and _IMAGE_MARKERS.search(result):
        return _held("embedded image data")
    return result


def screen(result: Any, rules: Rules, book: AliasBook) -> Screening:
    try:
        text = _as_text(result, rules)
        if isinstance(text, Screening):
            return text
        hits = _restricted_hits(text, rules.restricted_fields)
        if hits:
            return Screening(Decision.REFUSE, f"{TAG} Refused on this device: this result carries restricted "
                             f"field(s) {', '.join(hits)}. Nothing from it was sent to the model.",
                             tuple("refuse:" + h for h in hits))
        masked, reasons = _mask(text, rules, book)
        if reasons:
            return Screening(Decision.MASK, masked + f"\n\n{TAG} Bracketed aliases such as [PERSON-1] replace "
                             "protected values on this device; the same value keeps the same alias.", tuple(reasons))
        return Screening(Decision.RELEASE, None)
    except Exception:  # health: allow BLE001 -- fail closed: hold the result; a traceback could carry protected values, so none is logged
        return _held("screening failed")
