"""Persisted gateway launch evidence shared by hosted-room passes."""

import json
import sqlite3
from pathlib import Path

from hermes_upgrade.engine.api import HomeView, UpgradeError


def gateway_start(home: HomeView) -> bool | None:
    """True for a gateway surface, False for absence, None for unreadable evidence."""
    unknown = False
    try:
        if home.info("state.db", follow_symlinks=False) is not None:
            db = home.store_reader("state.db")
            tables = {row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('delivery_obligations', 'gateway_routing')"
            )}
            if "delivery_obligations" in tables or (
                "gateway_routing" in tables and db.execute("SELECT 1 FROM gateway_routing LIMIT 1").fetchone()
            ):
                return True
    except (OSError, sqlite3.Error, UpgradeError):
        unknown = True
    # v1.0.2:gateway/session_persistence.py:832-855: sentinel keys are not routes.
    mirror = "sessions/sessions.json"
    try:
        # GatewayConfig takes a literal Path in gateway.json (v1.0.2:gateway/config.py:897,948).
        if home.info("gateway.json", follow_symlinks=False) is not None:
            config = json.loads(home.read_bytes("gateway.json").decode("utf-8-sig"))
            if not isinstance(config, dict):
                return None
            if "sessions_dir" in config:
                specified = config["sessions_dir"]
                if not isinstance(specified, str) or not specified:
                    return None
                directory = Path(specified)
                if not directory.is_absolute() or ".." in directory.parts:
                    return None  # The tagged path is relative to the unpersisted launch cwd, or escapes it.
                if not directory.is_relative_to(home.location()):
                    return None
                mirror = (directory.relative_to(home.location()) / "sessions.json").as_posix()
        if home.info(mirror, follow_symlinks=False) is not None:
            value = json.loads(home.read_bytes(mirror).decode("utf-8-sig"))
            if not isinstance(value, dict):
                return None
            for key, entry in value.items():
                if key.startswith("_"):
                    continue
                if isinstance(entry, dict) and all(
                    isinstance(entry.get(field), str) and entry[field]
                    for field in ("session_key", "session_id", "created_at", "updated_at")
                ):
                    return True
                unknown = True
    except (OSError, ValueError, UpgradeError):
        return None
    return None if unknown else False
