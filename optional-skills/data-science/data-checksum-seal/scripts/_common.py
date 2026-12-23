"""_common.py — shared helper module for the data-analysis skills.

Helpers provided:
- atomic no-clobber file writing (write_new_text / write_new_bytes)
- pre-open denylist checking (denylist_matches)
- streaming SHA-256 hashing (sha256_file / sha256_bytes)
- portable UTC ISO-8601 timestamps (now_utc / fmt_utc), no time zone database needed
- unified JSON receipt emission including skill and stage (emit_json / make_receipt)
- secret redaction for sample output (redact_text)

This module is copied identically into every data-analysis skill folder so each
installed skill is self-contained. All six copies must share one SHA-256.
Python 3.13+ standard library only. Bytecode writing must be disabled
(PYTHONDONTWRITEBYTECODE=1 and python3 -B).
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import hashlib
import json
import os
import re
import sys

SCHEMA_VERSION = "1.0"
_READ_CHUNK = 1 << 20


# ---------------------------------------------------------------------------
# Error types with documented exit codes (shared table)
# ---------------------------------------------------------------------------

class SkillError(Exception):
    """Base error carrying the documented exit code."""

    exit_code = 1

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InternalError(SkillError):
    exit_code = 1


class UsageError(SkillError):
    exit_code = 2


class VerifyError(SkillError):
    exit_code = 3


class NoClobberError(SkillError):
    exit_code = 4


class MissingDependencyError(SkillError):
    exit_code = 5


class DenylistedError(SkillError):
    exit_code = 6


# ---------------------------------------------------------------------------
# Time helpers (portable UTC; no time zone database required)
# ---------------------------------------------------------------------------

def now_utc() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def fmt_utc(dt: _dt.datetime | None = None) -> str:
    """ISO-8601 UTC timestamp with a trailing Z, for example 2026-12-22T16:20:00Z."""
    dt = dt or now_utc()
    if dt.tzinfo is None:
        raise InternalError("naive datetime passed to fmt_utc")
    return dt.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Hashing (streaming, bounded memory)
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str, chunk: int = _READ_CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Atomic no-clobber writing
# ---------------------------------------------------------------------------

def write_new_bytes(path: str, data: bytes) -> None:
    """Write a brand-new file atomically; refuse to clobber. Exit 4 on refusal.

    Writes <path>.tmp then hard-links it into place; a failed link because the
    destination exists raises NoClobberError. A .tmp left behind after a failure
    is reported by path and never deleted automatically.
    """
    if os.path.exists(path):
        raise NoClobberError(f"refusing to overwrite existing file: {path}")
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        raise NoClobberError(f"refusing to overwrite existing temp file: {tmp}")
    with open(tmp, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, path)
    except OSError:
        # Cross-device fallback: exclusive create.
        try:
            with open(path, "xb") as fh:
                fh.write(data)
        except FileExistsError:
            raise NoClobberError(f"refusing to overwrite existing file: {path}")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_new_text(path: str, text: str) -> None:
    write_new_bytes(path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Pre-open denylist checking
# ---------------------------------------------------------------------------

def denylist_matches(path: str, patterns: list[str]) -> str | None:
    """Return the matching denylist pattern for path, or None.

    Matches the full path, the basename, and the path with a leading './'.
    Patterns are shell-style globs (fnmatch) such as '*.env' or '/etc/nut/*'.
    Checked BEFORE any bytes are read.
    """
    norm = os.path.normpath(path)
    candidates = {path, norm, os.path.basename(norm), "./" + norm}
    for pat in patterns:
        for cand in candidates:
            if fnmatch.fnmatch(cand, pat) or fnmatch.fnmatch(cand, pat.rstrip("/")):
                return pat
    return None


class DenylistError(SkillError):
    """The denylist file is missing, unreadable, or malformed: callers fail closed."""
    exit_code = 2


def load_denylist(path: str) -> list[str]:
    """Load denylist patterns and fail closed on any problem.

    Raises DenylistError when the file is missing, unreadable, not UTF-8, not
    valid JSON, not a JSON object, lacks a "patterns" key, or "patterns" is not
    a list of strings. Callers must refuse to continue (non-zero exit) instead
    of falling back to an empty denylist.
    """
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise DenylistError(f"denylist unreadable: {exc.__class__.__name__}") from exc
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DenylistError("denylist is not valid UTF-8 JSON") from exc
    if not isinstance(doc, dict) or "patterns" not in doc:
        raise DenylistError("denylist has no 'patterns' key")
    pats = doc["patterns"]
    if not isinstance(pats, list) or not all(isinstance(x, str) and x for x in pats):
        raise DenylistError("denylist 'patterns' is not a list of non-empty strings")
    return list(pats)


# ---------------------------------------------------------------------------
# Redaction (no secret value is ever echoed)
# ---------------------------------------------------------------------------

_REDACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("bearer", re.compile(r"(?i)Authorization:\s*Bearer\s+[A-Za-z0-9._~+/=-]+")),
    ("api_key", re.compile(r"\b(?:hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{12,}|"
                           r"gho_[A-Za-z0-9]{12,}|xoxb-[A-Za-z0-9-]{8,}|xoxp-[A-Za-z0-9-]{8,})\b")),
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{12,}")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{12,}\b")),
    ("private_key", re.compile(r"-----BEGIN(?: [A-Z0-9 ]*)? PRIVATE KEY-----")),
    ("password", re.compile(r"(?i)\b(?:password|passwd|pwd)\s*[=:]\s*\S+")),
    ("kv_secret", re.compile(r"\b(?:TOKEN|API_KEY|PASSWORD|SECRET)=[^\s\"'&,;]+")),
    ("presigned", re.compile(r"\b(?:X-Amz-Signature|sig)=[0-9a-fA-F]{16,}\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]


def redact_text(text: str) -> tuple[str, int]:
    """Replace secret-shaped runs with [REDACTED:<class>]. Returns (text, count)."""
    count = 0
    for cls, pat in _REDACT_PATTERNS:
        text, n = pat.subn(f"[REDACTED:{cls}]", text)
        count += n
    return text, count


# ---------------------------------------------------------------------------
# Unified JSON receipt emission (skill + stage are mandatory top-level fields)
# ---------------------------------------------------------------------------

def emit_json(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


def make_receipt(skill: str, stage: str, **fields) -> dict:
    """Build a receipt dict. skill and stage are always present as strings."""
    if not isinstance(skill, str) or not skill:
        raise InternalError("receipt skill must be a non-empty string")
    if not isinstance(stage, str) or not stage:
        raise InternalError("receipt stage must be a non-empty string")
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "skill": skill,
        "stage": stage,
        "started_utc": now_utc().isoformat(timespec="seconds"),
        "finished_utc": now_utc().isoformat(timespec="seconds"),
        "finished_utc_iso": fmt_utc(),
    }
    receipt.update(fields)
    return receipt


def run_exit(exc: SkillError) -> int:
    return exc.exit_code