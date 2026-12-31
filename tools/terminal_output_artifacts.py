"""Publish completed terminal output as an opaque, pageable reference."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
import time
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from agent.redact import redact_terminal_output
from agent.redact_headers import redact_unterminated_quoted_headers
from agent.redaction.as_read import strip_codes
from agent.redaction.cut import SPILL_CAP_NOTICE, clean_cut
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


def _consume_capture(source: str | TerminalCapture) -> tuple[str, bool, str]:
    """``(raw output, whether the cap cut it, what followed the cap)``."""
    if not host_feature_enabled("tool_host_artifacts"):
        raise OSError("Terminal output is unavailable")
    directory = _cache_dir("terminal-output")
    if isinstance(source, TerminalCapture):
        with source:
            if source.directory.resolve() != directory:
                raise OSError("Terminal output belongs to another profile")
            return source.getvalue().removeprefix("\ufeff"), source.capped, source.after

    # Older providers return a path. Keep the same profile and regular-file checks.
    raw = Path(source)
    if raw.parent.resolve() != directory:
        raise OSError("Unrecognized terminal output path")
    try:
        text = _read_regular(raw).decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
        capped = text.endswith(SPILL_CAP_NOTICE)
        return text.removesuffix(SPILL_CAP_NOTICE), capped, ""
    finally:
        with suppress(OSError):
            raw.unlink()


@dataclass(frozen=True)
class RedactedOutput:
    """A finished command's output, safe to save. ``clean``: it is whole and nothing in it had to be hidden."""
    text: str
    capped: bool
    clean: bool


def redact_capture(source: str | TerminalCapture, command: str, control_markers: tuple[str, ...]) -> RedactedOutput:
    hide = partial(redact_terminal_output, command=command, force=True)
    text, capped, after = _consume_capture(source)
    text, after = text.replace("\r\n", "\n"), after.replace("\r\n", "\n")
    removed_control = False
    for marker in control_markers:
        if marker and (split := _split_cwd_marker(text, marker)):
            # The removed line can still straddle a cut in the preview.
            # A clean artifact no longer proves those fragments were safe.
            removed_control = True
            text = split[1]
    if after:
        text = text[:clean_cut(text + after, len(text), hide, keep="head")]
    elif capped:  # an older provider's file: what followed the cap is unknown
        text = _trim_capped_tail(text)
    shown = strip_codes(text, hide)
    if capped:
        shown = redact_unterminated_quoted_headers(shown)
    redacted = hide(shown)
    return RedactedOutput(redacted, capped, not removed_control and not capped and redacted == strip_ansi(text))


def save_terminal_output(output: RedactedOutput, total_chars: int | None) -> dict:
    text = output.text
    if output.capped:
        text += "\n... [capture limit reached, remaining output unavailable] ...\n"
    content = text.encode("utf-8", errors="replace")
    if len(content) > _MAX_BYTES:
        raise OSError("Redacted terminal output exceeds the artifact size limit")
    return _store(content, total_chars, output.capped)


def publish_terminal_output(source: str | TerminalCapture, total_chars: int | None, command: str,
                            control_markers: tuple[str, ...]) -> dict:
    return save_terminal_output(redact_capture(source, command, control_markers), total_chars)


def read_terminal_output(reference: str) -> bytes:
    match = _REFERENCE.fullmatch(reference)
    if match is None or not host_feature_enabled("tool_host_artifacts"):
        raise OSError("Terminal output reference is invalid or unavailable")
    path = _cache_dir("artifacts/terminal-output") / f"{match.group(1)}.txt"
    return _read_regular(path, cutoff=time.time() - _TTL_SECONDS)
