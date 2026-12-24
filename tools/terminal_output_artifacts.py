"""Publish completed terminal output as an opaque, pageable reference."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
import time
from contextlib import suppress
from pathlib import Path

from agent.redact import redact_terminal_output
from agent.redact_headers import redact_unterminated_quoted_headers
from hermes_constants import get_hermes_home
from terminal_backends.environment_output import TerminalCapture
from terminal_backends.environment_session_env import _split_cwd_marker
from tools.context import host_feature_enabled
from utils.spill_safety import ensure_spill_dir
from utils import atomic_write_bytes
from utils.text import strip_ansi

PREFIX = "hermes-artifact://"
_KIND = "terminal-output"
_REFERENCE = re.compile(r"hermes-artifact://terminal-output/([A-Za-z0-9_-]{32})")
_MAX_BYTES = 32 * 1024 * 1024
_TTL_SECONDS = 7 * 86400


def _cache_dir(relative: str) -> Path:
    # Allow a profile's relocated ``cache`` symlink, while still refusing links at or below it.
    base = (get_hermes_home().resolve() / "cache").resolve()
    root = base / relative
    if root.resolve() != root:
        raise OSError("Terminal output cache uses a linked directory")
    return root


def _trim_capped_tail(text: str) -> str:
    # A token cut by the cap might be too short for the normal credential
    # matcher. Omit its trailing fragment without dropping a giant line.
    if fragment := re.match(r"\S+", text[-4096:][::-1]):
        return text[:-fragment.end()]
    return text


def _read_regular(path: Path, *, cutoff: float = 0) -> bytes:
    if path.is_symlink():
        raise OSError("Terminal output is a linked file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mtime < cutoff:
            raise OSError("Terminal output is unavailable or expired")
        content = handle.read(_MAX_BYTES + 1)
    if len(content) > _MAX_BYTES:
        raise OSError("Terminal output exceeds the artifact size limit")
    return content


def _store(content: bytes, total_chars: int | None, capped: bool) -> dict:
    root = ensure_spill_dir(_cache_dir("artifacts/terminal-output"))
    cutoff = time.time() - _TTL_SECONDS
    for old in root.glob("*.txt"):
        with suppress(OSError):
            if old.lstat().st_mtime < cutoff:
                old.unlink()
    token = secrets.token_urlsafe(24)
    atomic_write_bytes(root / f"{token}.txt", content, mode=0o600)
    return {
        "id": f"{_KIND}:{token}",
        "uri": f"{PREFIX}{_KIND}/{token}",
        "kind": _KIND,
        "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "total_chars": total_chars,
        "truncated": True,  # The inline preview omitted output.
        "capture_capped": capped,
    }


def discard_terminal_output(source: str | TerminalCapture) -> None:
    """Forget the original when a plugin supplies a replacement."""
    if isinstance(source, TerminalCapture):
        source.close()
        return
    raw = Path(source)
    if host_feature_enabled("tool_host_artifacts") and raw.parent.resolve() == _cache_dir("terminal-output"):
        raw.unlink(missing_ok=True)


def _consume_capture(source: str | TerminalCapture) -> tuple[str, bool]:
    if not host_feature_enabled("tool_host_artifacts"):
        raise OSError("Terminal output is unavailable")
    directory = _cache_dir("terminal-output")
    if isinstance(source, TerminalCapture):
        with source:
            if source.directory.resolve() != directory:
                raise OSError("Terminal output belongs to another profile")
            text = source.getvalue().removeprefix("\ufeff")
            if source.capped:
                text = _trim_capped_tail(text)
            return text, source.capped

    # Older providers return a path. Keep the same profile and regular-file checks.
    raw = Path(source)
    if raw.parent.resolve() != directory:
        raise OSError("Unrecognized terminal output path")
    try:
        text = _read_regular(raw).decode("utf-8-sig", errors="replace")
        cap_marker = "[spill capped at 5,000,000 chars] ..."
        stripped = text.rstrip()
        capped = stripped.endswith(cap_marker)
        if capped:
            text = _trim_capped_tail(stripped[:-len(cap_marker)])
        return text, capped
    finally:
        with suppress(OSError):
            raw.unlink()


def publish_terminal_output(source: str | TerminalCapture, total_chars: int | None, command: str,
                            control_markers: tuple[str, ...]) -> dict:
    text, capped = _consume_capture(source)
    text = text.replace("\r\n", "\n")
    for marker in control_markers:
        if marker and (split := _split_cwd_marker(text, marker)):
            text = split[1]
    clean = strip_ansi(text)
    if capped:
        clean = redact_unterminated_quoted_headers(clean)
    redacted = redact_terminal_output(clean, command, force=True)
    if capped:
        redacted += "\n... [capture limit reached, remaining output unavailable] ...\n"
    cleaned = redacted.encode("utf-8", errors="replace")
    if len(cleaned) > _MAX_BYTES:
        raise OSError("Redacted terminal output exceeds the artifact size limit")
    return _store(cleaned, total_chars, capped)


def read_terminal_output(reference: str) -> bytes:
    match = _REFERENCE.fullmatch(reference)
    if match is None or not host_feature_enabled("tool_host_artifacts"):
        raise OSError("Terminal output reference is invalid or unavailable")
    path = _cache_dir("artifacts/terminal-output") / f"{match.group(1)}.txt"
    return _read_regular(path, cutoff=time.time() - _TTL_SECONDS)
