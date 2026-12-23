"""Text Hermes puts into the conversation itself (hook context, webhook payloads, script output):
whole up to the tool-result limit, beyond it a head/tail preview plus the file holding all of it.

``spill_injected`` is the entry point. ``spill_if_oversized`` is the same with an explicit config:
hook context uses it because ``hooks.output_spill`` in config.yaml may pin its own ``max_chars``,
preview sizes and ``directory``, or turn spilling off (``enabled: false``).

Without a configured directory the text goes to ``cache/spillover``, beside oversized tool results:
that folder reaches the sandboxes and is swept once no message names the file. Never raises: an I/O
failure still returns the preview and says the full text is unavailable.
"""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Optional

from terminal_backends.credential_files import to_agent_visible_cache_path
from tools.results import (
    DEFAULT_RESULT_SIZE_CHARS, _coerce_int, _coerce_positive_int, _prune_spillover_once, get_spillover_dir,
)
from utils.spill_safety import ensure_spill_dir, write_text_exclusive

logger = logging.getLogger(__name__)


DEFAULT_MAX_CHARS = DEFAULT_RESULT_SIZE_CHARS
DEFAULT_PREVIEW_HEAD = 500
DEFAULT_PREVIEW_TAIL = 500
DEFAULT_ENABLED = True
# Each end of ``spill_injected``'s preview. Wider than a hook's: the reader may be a session without
# file tools (the default webhook toolset has none), for which the preview is all there is.
INJECTED_PREVIEW_CHARS = 4_000


def get_spill_config(default_max_chars: int = DEFAULT_MAX_CHARS) -> dict[str, Any]:
    """Return resolved hook output-spill config; *default_max_chars* applies when config.yaml sets no
    ``max_chars``. Never raises."""
    section: dict[str, Any] = {}
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        hooks = cfg.get("hooks") if isinstance(cfg, dict) else None
        if isinstance(hooks, dict) and isinstance(hooks.get("output_spill"), dict):
            section = hooks["output_spill"]
    except Exception:
        section = {}
    enabled_raw = section.get("enabled", DEFAULT_ENABLED)
    directory = section.get("directory")
    return {
        "enabled": bool(enabled_raw) if enabled_raw is not None else DEFAULT_ENABLED,
        "max_chars": _coerce_positive_int(section.get("max_chars"), default_max_chars),
        # head/tail allow zero (empty tail), max_chars must be positive.
        "preview_head": _coerce_int(section.get("preview_head"), DEFAULT_PREVIEW_HEAD, 0),
        "preview_tail": _coerce_int(section.get("preview_tail"), DEFAULT_PREVIEW_TAIL, 0),
        "directory": directory if isinstance(directory, str) else None,
    }


def _configured_spill_dir(directory: str, session_id: Optional[str]) -> Path:
    """Per-session folder under a configured directory; the session id is sanitised so it can't escape."""
    session_segment = (session_id or "no-session").replace("/", "_").replace("\\", "_").replace("..", "_")
    return Path(os.path.expanduser(directory)) / session_segment


def save_full_text(
    text: str, *, directory: Optional[str] = None, session_id: Optional[str] = None, by_content: bool = False,
) -> str:
    """Save *text* and return the clause a notice carries about it: ``full content saved to <path>``, or
    why the agent cannot read it. ``by_content`` names the file after the text, so saving the same text
    again gives the same clause (system prompt bytes must not change between renders)."""
    # Trailing newline so tail readers don't report "missing newline".
    data = text if text.endswith("\n") else text + "\n"
    name = hashlib.sha256(data.encode("utf-8", errors="replace")).hexdigest()[:32] if by_content else uuid.uuid4().hex
    try:
        # Injected text may embed raw secrets: private files, and an exclusive create that refuses
        # symlinks. The shared spillover folder keeps its own mode, because the sandboxes mount it.
        spill_dir = _configured_spill_dir(directory, session_id) if directory else get_spillover_dir()
        ensure_spill_dir(spill_dir, private=bool(directory))
        path = spill_dir / f"{name}.txt"
        write_text_exclusive(path, data, private=True, overwrite=by_content, errors="replace")
        visible = to_agent_visible_cache_path(str(path), host_spill=True)
    except Exception as exc:  # health: allow BLE001 -- a disk failure must never blow up the turn; logged, and the notice says so
        logger.warning("saving oversized injected text failed: %s", exc)
        return "full content unavailable — spill write failed"
    if not directory:
        _prune_spillover_once()
    # Never a "." right after the path: the archive sweep reads the file name out of this text.
    return f"full content saved to {visible}; open it with read_file" if visible else "full content unavailable in this sandbox"


def spill_if_oversized(
    text: str, *, session_id: Optional[str] = None, source: str = "hook output", config: Optional[dict[str, Any]] = None,
) -> str:
    """Spill ``text`` to disk if it exceeds the configured cap.

    Returns ``text`` unchanged (under cap, disabled, or empty) or a preview
    string pointing at the full content. Non-string input is ``str()``-coerced;
    ``source`` labels the preview header; ``config`` overrides config.yaml.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:
            return ""
    cfg = config if config is not None else get_spill_config()
    if not cfg.get("enabled", True):
        return text
    if len(text) <= int(cfg.get("max_chars") or DEFAULT_MAX_CHARS):
        return text
    head = int(cfg.get("preview_head") or 0)
    tail = int(cfg.get("preview_tail") or 0)
    total = len(text)
    parts = [f"[{source} truncated — {total:,} chars; "
             f"{save_full_text(text, directory=cfg.get('directory'), session_id=session_id)}]"]
    if head > 0 and text[:head]:
        parts.extend(["--- head ---", text[:head]])
    if tail > 0 and total > head:
        parts.extend(["--- tail ---", text[-tail:]])
    return "\n".join(parts)


def spill_injected(text: str, *, source: str, limit: int = DEFAULT_MAX_CHARS) -> str:
    """*text* whole up to *limit* characters, else its preview plus the saved file. Not configurable:
    ``hooks.output_spill`` is about hooks."""
    return spill_if_oversized(text, source=source, config={
        "max_chars": limit, "preview_head": INJECTED_PREVIEW_CHARS, "preview_tail": INJECTED_PREVIEW_CHARS})


__all__ = [
    "DEFAULT_ENABLED",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_PREVIEW_HEAD",
    "DEFAULT_PREVIEW_TAIL",
    "INJECTED_PREVIEW_CHARS",
    "get_spill_config",
    "save_full_text",
    "spill_if_oversized",
    "spill_injected",
]
