"""Spill oversized hook-injected context to disk with a preview placeholder.

Hook ``{"context": ...}`` output rides EVERY subsequent API call, so a large blob
inflates every turn and breaks the prompt-cache prefix. Above
``hooks.output_spill.max_chars`` (default 10000) the text is written under
``hooks.output_spill.directory`` (default ``<HERMES_HOME>/hook_outputs/<session>``)
and the payload becomes a ``preview_head``/``preview_tail`` excerpt plus the path.
``enabled: false`` disables. Never raises: an I/O failure still returns a preview.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from agent.context_budget import get_active_context_budget, resolve_dynamic_budget
from terminal_backends.credential_files import to_agent_visible_cache_path
from tools.results import _coerce_int, _coerce_positive_int

logger = logging.getLogger(__name__)


DEFAULT_MAX_CHARS = 10_000
DEFAULT_PREVIEW_HEAD = 500
DEFAULT_PREVIEW_TAIL = 500
DEFAULT_ENABLED = True


def get_spill_config(
    *,
    context_length: Optional[int] = None,
    used_tokens: Optional[int] = None,
    max_output_tokens: int = 0,
) -> dict[str, Any]:
    """Return resolved hook output-spill config. Never raises."""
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
    raw_max_chars = section.get("max_chars")
    explicit_max = _coerce_positive_int(raw_max_chars, 0) if raw_max_chars is not None else 0
    if explicit_max > 0:
        max_chars = explicit_max
    else:
        if context_length is None:
            active = get_active_context_budget()
            if active is not None:
                context_length = active.context_length
                if used_tokens is None:
                    used_tokens = active.used_tokens
                if max_output_tokens == 0:
                    max_output_tokens = active.max_output_tokens
        if context_length is not None:
            max_chars = resolve_dynamic_budget(
                "hook_context",
                context_length=context_length,
                used_tokens=used_tokens,
                max_output_tokens=max_output_tokens,
            )
        else:
            max_chars = DEFAULT_MAX_CHARS
    return {
        "enabled": bool(enabled_raw) if enabled_raw is not None else DEFAULT_ENABLED,
        "max_chars": max_chars,
        # head/tail allow zero (empty tail), max_chars must be positive.
        "preview_head": _coerce_int(section.get("preview_head"), DEFAULT_PREVIEW_HEAD, 0),
        "preview_tail": _coerce_int(section.get("preview_tail"), DEFAULT_PREVIEW_TAIL, 0),
        "directory": directory if isinstance(directory, str) else None,
    }


def _resolve_spill_dir(directory_override: Optional[str], session_id: Optional[str]) -> Path:
    """Per-session spill directory; session id is sanitised so it can't escape ``base``."""
    if directory_override:
        base = Path(os.path.expanduser(directory_override))
    else:
        from hermes_constants import get_hermes_home
        base = Path(get_hermes_home()) / "hook_outputs"
    session_segment = (session_id or "no-session").replace("/", "_").replace("\\", "_").replace("..", "_")
    return base / session_segment


def spill_if_oversized(
    text: str,
    *,
    session_id: Optional[str] = None,
    source: str = "hook",
    config: Optional[dict[str, Any]] = None,
    context_length: Optional[int] = None,
    used_tokens: Optional[int] = None,
    max_output_tokens: int = 0,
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
    cfg = (
        config
        if config is not None
        else get_spill_config(
            context_length=context_length,
            used_tokens=used_tokens,
            max_output_tokens=max_output_tokens,
        )
    )
    if not cfg.get("enabled", True):
        return text
    if len(text) <= int(cfg.get("max_chars") or DEFAULT_MAX_CHARS):
        return text
    head = int(cfg.get("preview_head") or 0)
    tail = int(cfg.get("preview_tail") or 0)

    # A disk failure must never blow up the turn — fall through to a preview
    # without a saved path.
    saved_path: Optional[str] = None
    try:
        spill_dir = _resolve_spill_dir(cfg.get("directory"), session_id)
        from utils.spill_safety import ensure_spill_dir, write_text_exclusive
        # Hook context may embed raw secrets: private perms + exclusive,
        # symlink-refusing create (the per-session dir is predictable).
        ensure_spill_dir(spill_dir, private=True)
        spill_path = spill_dir / f"{uuid.uuid4().hex}.txt"
        # Trailing newline so tail readers don't report "missing newline".
        write_text_exclusive(spill_path, text if text.endswith("\n") else text + "\n", private=True)
        saved_path = to_agent_visible_cache_path(str(spill_path), host_spill=True)
        unavailable = "unavailable in this sandbox"
    except Exception as exc:
        logger.warning("hook output spill failed: %s", exc)
        unavailable = "unavailable — spill write failed"

    total = len(text)
    parts = [
        f"[{source} output truncated — {total:,} chars; full content "
        + (f"saved to {saved_path}]" if saved_path else f"{unavailable}]"),
    ]
    if head > 0 and text[:head]:
        parts.extend(["--- head ---", text[:head]])
    if tail > 0 and total > head:
        parts.extend(["--- tail ---", text[-tail:]])
    return "\n".join(parts)


__all__ = [
    "DEFAULT_ENABLED",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_PREVIEW_HEAD",
    "DEFAULT_PREVIEW_TAIL",
    "get_spill_config",
    "spill_if_oversized",
]
