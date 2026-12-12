"""Recognize stored bases the tagged daily writers can select."""

import json
import re
import sqlite3
from collections.abc import Iterator
from functools import cache

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.release_data import defaults

PREFIX = "daily_once:"
_FEATURE = "hermes.feature_disabled.count"
_DESKTOP = "hermes.desktop.feature_use"
_CONFIG = "hermes.config.off_default"
# v1.0.0..v1.0.2:hermes_cli/observability/shared_metrics_contract.py:435-441,691-716.
_EVENTS = {"disabled", "re_enabled"}
_KINDS = {"compression", "curator", "memory", "platform", "plugin", "setting", "skill", "toolset"}
_AREAS = frozenset({
    "settings_about", "settings_billing", "settings_config_advanced", "settings_config_appearance",
    "settings_config_browser", "settings_config_chat", "settings_config_memory", "settings_config_model",
    "settings_config_safety", "settings_config_voice", "settings_config_workspace", "settings_gateway",
    "settings_keybinds", "settings_keys", "settings_notifications", "settings_other", "settings_providers",
    "settings_sessions", "settings_vault", "browser_pane", "file_pane", "review_pane", "terminal_pane",
    "command_palette", "find_in_page", "model_picker", "session_picker", "session_switcher",
    "appearance_art_custom", "appearance_art_default", "appearance_art_none", "appearance_mode_auto",
    "appearance_mode_dark", "appearance_mode_light", "interface_mode_advanced", "interface_mode_simple",
    "bot_mode", "classic_sidebar", "simplified_sidebar", "projects", "session_search", "skins",
    "sidebar_messaging_eligible", "sidebar_messaging_hidden", "sidebar_messaging_tooltip_shown",
    "voice_conversation", "voice_dictation", "voice_read_aloud_on", "voice_read_aloud_played",
    "voice_wake_word_fired", "voice_wake_word_on", "agents", "artifacts", "capabilities",
    "command_center", "cron",
    "extension_page", "kanban", "messaging", "profiles", "session_import", "starmap", "webhooks", "other",
})
# Added at v1.0.1 shared_metrics_contract.py:708-709 (absent at v1.0.0).
_EARLY_AREAS = _AREAS - {
    "sidebar_messaging_eligible", "sidebar_messaging_hidden", "sidebar_messaging_tooltip_shown",
}
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._:/@+\-]*")
_NOT_SETTINGS = {("telemetry",), ("onboarding",), ("monitoring", "install_id")}
_REFERENCE = re.compile(r"\btelemetry_state\b", re.IGNORECASE)


# v1.0.2 shared_metrics_config_off_default.py:43-67 projects DEFAULT_CONFIG to setting paths.
# Original: project only the closed vocabulary, without needing the defaults' values.
def _settings(node: dict, prefix: tuple[str, ...] = ()) -> Iterator[str]:
    for key, value in node.items():
        if not isinstance(key, str) or key.startswith("_"):
            continue
        parts = (*prefix, key)
        path = ".".join(parts)
        if parts not in _NOT_SETTINGS and len(path) <= 96 and _IDENTIFIER.fullmatch(path):
            yield path
            if isinstance(value, dict):
                yield from _settings(value, parts)


# Original: cache the closed, release-owned DEFAULT_CONFIG key projection.
@cache
def _setting_paths(target: str) -> frozenset[str]:
    return frozenset(_settings(defaults(target)))


# Surface and an admissible resource can be supplied independently of the stored base.
# Copied from hermes-agent v1.0.2 hermes_cli/observability/shared_metrics_contract.py:1250-1263; changes: cut.
def _valid(metric: str, dims: dict, target: str) -> bool:
    if not all(isinstance(value, str) for value in dims.values()):
        return False
    if metric == _DESKTOP:
        areas = _EARLY_AREAS if target == "1.0.0" else _AREAS
        return dims.keys() == {"area"} and dims["area"] in areas
    if metric == _CONFIG:
        return (dims.keys() == {"origin", "setting"} and dims["origin"] in {"custom", "former_default"}
                and dims["setting"] in _setting_paths(target))
    return (metric == _FEATURE and dims.keys() == {"event", "kind", "name"}
            and dims["event"] in _EVENTS and dims["kind"] in _KINDS
            and len(dims["name"]) <= 64 and _IDENTIFIER.fullmatch(dims["name"]) is not None)


# Original: invert the key generation at v1.0.2 shared_metrics.py:359-362,187-188 by round trip.
def old_base(key: str, target: str) -> bool:
    if not key.startswith(PREFIX):
        return False
    metric, _, suffix = key.removeprefix(PREFIX).partition(":")
    if metric not in (_FEATURE, _DESKTOP, _CONFIG):
        return False
    try:
        dims = json.loads(suffix)
    except (ValueError, RecursionError):
        return False
    return (isinstance(dims, dict) and _valid(metric, dims, target)
            and suffix == json.dumps(dims, sort_keys=True, separators=(",", ":")))


# Original: leave observer-bearing stores to the real application, as for the schema carry.
def _observed(db: sqlite3.Connection) -> bool:
    for kind, table, sql in db.execute("SELECT type,tbl_name,sql FROM sqlite_schema WHERE sql IS NOT NULL"):
        if kind in ("view", "trigger") and (_REFERENCE.search(sql) or table.casefold() == "telemetry_state"):
            return True
        if kind == "table" and any(
            "telemetry_state" in (table.casefold(), row[2].casefold())
            for row in db.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,))
        ):
            return True
    return False


# Original: scan only the old-key namespace; never select a dated-only dimension set.
def bases(db: sqlite3.Connection, target: str) -> Iterator[str]:
    if (sqlitex.table_exists(db, "telemetry_state")
            and {"key", "value"} <= sqlitex.columns(db, "telemetry_state").keys() and not _observed(db)):
        for (key,) in db.execute(
            "SELECT key FROM telemetry_state WHERE key COLLATE BINARY >= ? AND key COLLATE BINARY < ? "
            "ORDER BY key COLLATE BINARY",
            (PREFIX, "daily_once;"),
        ):
            if isinstance(key, str) and old_base(key, target):
                yield key
