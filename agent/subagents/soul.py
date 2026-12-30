"""``delegation.persistent_agent``: the contract file every delegated child's system prompt starts with."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from agent.subagents import config as delegation_config
from hermes_constants import get_hermes_home
from utils import is_truthy_value

logger = logging.getLogger(__name__)

_DEFAULT_SOUL = Path("profiles", "sub-engine", "SUB_ENGINE_SOUL.md")  # under the Hermes home


def persistent_soul_path() -> Optional[Path]:
    """The contract file, or None while ``delegation.persistent_agent`` is off (the default).
    ``persistent_agent_soul_path`` may use ``~`` and is relative to the Hermes home; empty = the default file there."""
    cfg = delegation_config._load_config()
    if not is_truthy_value(cfg.get("persistent_agent"), default=False):
        return None
    configured = str(cfg.get("persistent_agent_soul_path") or "").strip()
    return get_hermes_home() / (os.path.expanduser(configured) if configured else _DEFAULT_SOUL)


def load_persistent_soul(path: Path) -> Optional[str]:
    """The contract at *path* through SOUL.md's gates, injection scan and truncation, or None (logged) when it is
    missing, empty or unreadable: delegation then runs on the standard child prompt.

    A scanner hit always BLOCKS here. ``load_soul_md`` only warns on the user's own SOUL.md because file-tool writes
    to that name need approval; this file may have any name, so nothing vouches for who wrote it."""
    from agent.prompt_builder import _read_text_with_timeout, _scan_context_content, _truncate_content
    from agent.safe_worker_policy import safe_worker_enabled
    from tools.context import host_feature_enabled

    if safe_worker_enabled() or not host_feature_enabled("context_files"):
        return None
    try:
        content = (_read_text_with_timeout(path) or "").strip()
    except (OSError, UnicodeError) as e:
        logger.warning("Could not read the persistent subagent soul %s (%s); subagents run without it", path, e)
        return None
    if not content:
        logger.warning("The persistent subagent soul %s has no content; subagents run without it", path)
        return None
    return _truncate_content(_scan_context_content(content, path.name), path.name, read_path=str(path))
