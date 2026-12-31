"""Explicit attachments on the side-agent verbs (``prompt.background`` / ``prompt.btw``).

Wire: ``attachments: [{path, mime}]`` — the shape ``prompt.submit`` / ``session.steer`` take on the
shared owner: images (png/jpeg/gif/webp) and audio / video staged for native input. Non-media files
travel as ``@file:`` refs in ``text``, exactly as on a main turn. Only the files the request names
are read: a side verb never takes the staged queue implicitly.

- Shared owner (``gateway/session_tui_side.py``): ``admit_attachments`` under ``capture_lease``, as
  ``/steer`` does — the side agent reads immutable retained copies, never the staging file.
- Legacy sidecar (``methods_prompt.py``): a named path must be one this session already admitted via
  ``image.attach`` / ``media.attach`` (``check_session_files``).

A backend predating the field refuses the key (shared owner ``invalid_params``; sidecar the
contract's ``4000`` unknown-key check), so named files are never dropped silently.

Consumers: ``gateway/session_tui_side.py``, ``tui_gateway/methods_prompt.py``,
``agent/side_question.py`` (``side_run_message``).
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any, Iterable


def parse_side_attachments(raw: Any) -> list[tuple[str, str]] | None:
    """Shape-check ``attachments``: ``None`` when absent, else ``[(path, mime)]``. Raises
    ``ValueError`` on anything ``admit_attachments`` would refuse by shape (empty list, extra keys,
    a MIME outside images/audio/video, more than the per-turn limit)."""
    if raw is None:
        return None
    from gateway.session_ingress_media import _ATTACHMENT_LIMIT, _admissible_mime
    if (not isinstance(raw, list) or not raw or len(raw) > _ATTACHMENT_LIMIT
            or any(not isinstance(item, dict) or set(item) != {"path", "mime"}
                   or not isinstance(item["path"], str) or not item["path"]
                   or not _admissible_mime(item["mime"]) for item in raw)):
        raise ValueError(f"attachments must be 1-{_ATTACHMENT_LIMIT} {{path, mime}} image/audio/video entries")
    return [(item["path"], item["mime"]) for item in raw]


def check_session_files(items: list[tuple[str, str]], queued: Iterable[str]) -> list[str]:
    """Sidecar: each named path must be one the session queued (``attached_images`` /
    ``attached_media``) and still a readable regular file (no symlink). Raises ``ValueError``."""
    queued = {str(path) for path in queued}
    paths = []
    for raw, _mime in items:
        path = Path(raw)
        if raw not in queued:
            raise ValueError(f"attachment is not staged on this session: {path.name}")
        try:
            info = os.lstat(path)
        except FileNotFoundError as exc:
            raise ValueError(f"attachment no longer exists: {path.name}") from exc
        if not stat.S_ISREG(info.st_mode) or not os.access(path, os.R_OK):
            raise ValueError(f"attachment must be a readable regular file: {path.name}")
        paths.append(str(path))
    return paths


def side_run_message(agent: Any, text: str, paths: list[str]) -> Any:
    """The side agent's user message: native content parts for each kind its route takes, else
    path notes — the routing a main turn's attachments get (``prompt_turn._route_turn_images``)."""
    if not paths:
        return text
    # The server-bound copy: prompt_turn's bodies resolve their helpers (``sys``, the routing
    # identity) on server.py's globals (``method_ctx.bind_module``), not on their own module.
    from tui_gateway import server
    return server._route_turn_images(agent, text, list(paths))  # ty: ignore[unresolved-attribute]
