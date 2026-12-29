"""Read-only lookups of the Codex side of a named custom provider.

Hermes sends only ``modelProvider = "<id>"`` to the codex app-server; base_url / env_key are
resolved on the Codex side from ``[model_providers.<id>]`` in ``$CODEX_HOME/config.toml`` (#75186),
and the runtime launches the app-server with ``-c model_provider="<id>"`` so the config's top-level
``model_provider`` is not required. A missing ``[model_providers.<id>]`` table still fails the first
turn as an opaque ``-32600 failed to load configuration: Model provider `<id>` not found``; callers
use these helpers to say what is missing before the turn runs.
"""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_PLACEHOLDER_BASE_URL = "https://…/v1"


def codex_config_path() -> Path:
    """``$CODEX_HOME/config.toml`` (blank counts as unset), otherwise ``~/.codex/config.toml``."""
    home = os.getenv("CODEX_HOME", "").strip() or str(Path.home() / ".codex")
    return Path(home).expanduser() / "config.toml"


def _load_toml(config_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Parsed Codex config, or ``None`` when it is unknown (missing, unreadable, not valid TOML).

    Unknown is deliberately not an empty config: codex may be running from a profile, ``-c``
    overrides, or another home, and a false "you are missing this" is worse than silence.
    """
    path = config_path if config_path is not None else codex_config_path()
    try:
        text = path.read_text(encoding="utf-8-sig")  # config-reader: ok — codex's own config.toml, not Hermes config.yaml
    except OSError:
        return None
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        logger.debug("codex config.toml at %s is not valid TOML", path, exc_info=True)
        return None
    return parsed if isinstance(parsed, dict) else None


def codex_provider_config(config_path: Optional[Path] = None) -> Optional[set[str]]:
    """Table names under ``[model_providers.*]``; ``None`` when the config is unknown.

    Keeping "unknown" distinct from "known and empty" is the whole point: a caller cannot tell a
    user what to add to a file it could not read, and codex may be running from a profile or ``-c``
    overrides rather than this file at all.
    """
    parsed = _load_toml(config_path)
    if parsed is None:
        return None
    tables = parsed.get("model_providers")
    if tables is None:
        return set()
    if not isinstance(tables, dict):
        return None
    return {str(name) for name in tables}


def model_provider_table_snippet(provider_id: str, *, base_url: str = "", env_key: str = "") -> str:
    """Copy-pasteable ``[model_providers.<id>]`` table. ``wire_api`` is always ``responses``
    (current Codex rejects ``chat``). Placeholders stand in for unknown base_url / env_key;
    the snippet never contains a secret value."""
    table = str(provider_id or "").strip()
    url = str(base_url or "").strip() or _PLACEHOLDER_BASE_URL
    key = str(env_key or "").strip() or "<PROVIDER_ID>_API_KEY"
    return (
        f"[model_providers.{toml_key(table)}]\n"
        f"base_url = {_toml_string(url)}\n"
        f"env_key = {_toml_string(key)}\n"
        f'wire_api = "responses"\n'
    )


def toml_key(name: str) -> str:
    """A TOML key as written in a table header: bare only when it is A-Za-z0-9_-."""
    name = str(name)
    if name and all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in name):
        return name
    return _toml_string(name)


def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
