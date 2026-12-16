"""Persisted gateway launch evidence shared by hosted-room passes (catalogue gateway.md:299, round 15).

Same evidence standard as the shared launch resolver's gateway surface (unmerged branch wt/launch,
`passes/launch.py:_gateway_surface`, after coordinator rulings L2-2/L2-5); replace this module with
that resolver's `gateway_start_established` when it is merged.

Evidence kind | Counts
--- | ---
`state.db:delivery_obligations` | only for targets before 0.21.1: from 0.21.1 a writer outside a gateway
    process can produce it (premise: "Ledger evidence requires a writer proved exclusive")
gateway routing rows | never alone: from 0.22.1 `hermes sessions repair-profiles --apply` moves rows
    with the same stored fields into the default store (v0.22.1:hermes_state_profile_repair.py:323-333;
    v1.0.2:hermes_cli/sessions_repair_profiles.py:174-176,334-368)
recognized `sessions.json` mirror entry | yes: written by the gateway's session store
    (v1.0.2:gateway/session_persistence.py:827-855, gateway/session.py:603-646)
empty routing table, bare home, supervisor marker, `gateway_state.json` | never
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from hermes_upgrade.engine.api import HomeView, UpgradeError
from hermes_upgrade.lib.writers import since


# Copied from hermes-agent v1.0.2 gateway/session.py:50-64; changes: docstring cut.
def _is_path_unsafe(value: object, *, strict: bool = True) -> bool:
    if not value:
        return False
    s = str(value)
    if ".." in s or (strict and ("/" in s or "\\" in s)):
        return True
    if not strict and s.startswith(("/", "\\")):
        return True
    return len(s) >= 2 and s[0].isalpha() and s[1] == ":"


# Original: whether SessionEntry.from_dict loads the entry (v1.0.2:gateway/session.py:95-107,603-646);
# an origin's platform is any non-blank string (the enum varies by tag; evidence of a past gateway).
def _entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    key, sid = entry.get("session_key"), entry.get("session_id")
    if not (isinstance(key, str) and key and isinstance(sid, str) and sid):
        return False
    if _is_path_unsafe(key, strict=False) or _is_path_unsafe(sid):
        return False
    origin = entry.get("origin")
    if isinstance(origin, dict) and not (
        "chat_id" in origin and isinstance(origin.get("platform"), str) and origin["platform"].strip()
    ):
        return False
    try:
        datetime.fromisoformat(entry["created_at"])
        datetime.fromisoformat(entry["updated_at"])
        dict(entry.get("metadata") or {})
    except (KeyError, TypeError, ValueError):
        return False
    return True


def gateway_start(home: HomeView, target: str) -> bool | None:
    """True for gateway-authored persisted evidence, False for none, None for unreadable evidence."""
    unknown = False
    if not since(target, "0.21.1"):
        try:
            if home.info("state.db", follow_symlinks=False) is not None:
                db = home.store_reader("state.db")
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table'"
                              " AND name='delivery_obligations'").fetchone():
                    return True
        except (OSError, sqlite3.Error, UpgradeError):
            unknown = True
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
            # A UTF-8 BOM is accepted from 0.21.6 (v0.21.6:gateway/session_persistence.py:286-293).
            raw = home.read_bytes(mirror).decode("utf-8-sig" if since(target, "0.21.6") else "utf-8")
            value = json.loads(raw)
            if not isinstance(value, dict):
                return None
            # v1.0.2:gateway/session_persistence.py:836-839: "_"-prefixed keys are sentinels, not routes.
            if any(not key.startswith("_") and _entry(entry) for key, entry in value.items()):
                return True
    except (OSError, ValueError, RecursionError, UpgradeError):
        return None
    return None if unknown else False
