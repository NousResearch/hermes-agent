"""Read-only lookups of the Codex side of a named custom provider.

Hermes sends only ``modelProvider = "<id>"`` to the codex app-server; base_url / env_key are
resolved on the Codex side from ``[model_providers.<id>]`` in ``$CODEX_HOME/config.toml`` (#75186).
Two prerequisites live in that file and neither is checked by Hermes today:

* the ``[model_providers.<id>]`` table — without it ``thread/start`` dies as
  ``-32600 failed to load configuration: Model provider `<id>` not found``;
* a top-level ``model_provider = "<id>"`` — codex 0.166.0-0.167.x validates every turn against its *current*
  provider and ``turn/start`` carries no provider field, so a thread started with ``modelProvider``
  is refused with ``-32600 This chat uses <id>, but your current provider is <other>``.

Both failures surface on the first turn only, as an opaque JSON-RPC error; callers use these
helpers to say what is missing before the turn runs.
"""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import Any, Iterable, Optional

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


def codex_provider_config(config_path: Optional[Path] = None) -> Optional[tuple[set[str], Optional[str]]]:
    """``(table ids, top-level model_provider)`` from one read; ``None`` when the config is unknown.

    The primitive both public lookups use. Keeping "unknown" distinct from "known and empty" is the
    whole point: a caller cannot tell a user what to add to a file it could not read, and codex may
    be running from a profile or ``-c`` overrides rather than this file at all.
    """
    parsed = _load_toml(config_path)
    if parsed is None:
        return None
    tables = parsed.get("model_providers")
    if tables is None:
        ids: set[str] = set()
    elif isinstance(tables, dict):
        ids = {str(name) for name in tables}
    else:
        return None
    current = parsed.get("model_provider")
    return ids, current.strip() if isinstance(current, str) and current.strip() else None


def model_provider_ids(config_path: Optional[Path] = None) -> Optional[set[str]]:
    """Table names under ``[model_providers.*]``; ``None`` when the config is unknown."""
    snapshot = codex_provider_config(config_path)
    return None if snapshot is None else snapshot[0]


def current_model_provider(config_path: Optional[Path] = None) -> Optional[str]:
    """Top-level ``model_provider``: codex's *current* provider, which every turn is validated against.

    ``None`` covers both "not set" and "unknown config"; codex falls back to ``openai`` in the
    unset case. Callers that must tell those apart use :func:`codex_provider_config`.
    """
    snapshot = codex_provider_config(config_path)
    return None if snapshot is None else snapshot[1]


def missing_model_provider_tables(
    provider_ids: Iterable[str], config_path: Optional[Path] = None,
) -> list[str]:
    """``provider_ids`` with no matching ``[model_providers.*]`` table, in input order, de-duplicated.

    An unknown config (``model_provider_ids`` returning ``None``) yields ``[]``: do not warn
    when we cannot tell whether the table is missing.
    """
    known = model_provider_ids(config_path)
    if known is None:
        return []
    missing: list[str] = []
    seen: set[str] = set()
    for raw in provider_ids:
        provider_id = str(raw)
        if provider_id in seen:
            continue
        seen.add(provider_id)
        if provider_id not in known:
            missing.append(provider_id)
    return missing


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
