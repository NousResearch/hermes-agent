"""Read-only proof of the route observed inside the locked boot loader; see displace."""

import json
from datetime import datetime
from sqlite3 import Connection, DatabaseError
from sqlite3 import Error as SQLiteError

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib import jsonio, sqlitex
from hermes_upgrade.passes.owner_boot_memory import State, messaging_lane, serving_home


# Copied from hermes-agent v0.22.6 gateway/session.py:48-62; changes: none (formatting).
def _path_unsafe(value: object, *, strict: bool) -> bool:
    if not value:
        return False
    text = str(value)
    if ".." in text or (strict and ("/" in text or "\\" in text)):
        return True
    if not strict and text.startswith(("/", "\\")):
        return True
    return len(text) >= 2 and text[0].isalpha() and text[1] == ":"


# Original: a usable identifier is a non-empty string the release admits.
def _safe(value: object, *, strict: bool) -> bool:
    return isinstance(value, str) and bool(value) and not _path_unsafe(value, strict=strict)


# Also SessionSource.from_dict :157-168. Held entries are not usable proof of a rename.
# Copied from hermes-agent v0.22.6 gateway/session.py:594-635; changes: validate only, require matching key.
def _entry(data: object, key: str, target: str) -> str | None:
    if not isinstance(data, dict) or data.get("session_key") != key or not _safe(key, strict=False):
        return None
    sid = data.get("session_id")
    if not _safe(sid, strict=True) or not sid.isprintable():
        return None
    origin = data.get("origin")
    if origin is not None:
        if not isinstance(origin, dict) or "chat_id" not in origin:
            return None
        label = origin.get("platform")
        if label not in ("api_server", "local") and messaging_lane(label, target) is not True:
            return None
    if data.get("platform") and not isinstance(data["platform"], str):
        return None
    if not isinstance(data.get("metadata") or {}, dict):
        return None
    try:
        datetime.fromisoformat(data["created_at"])
        datetime.fromisoformat(data["updated_at"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return sid


# Original: require a readable regular file or absence, not a link or an unknown scope.
def _document(home: HomeView, path: str) -> dict | None:
    info = home.info(path, follow_symlinks=False)
    if info is None:
        return {} if not home.exists(path) else None
    if info.kind != "file" or not home.is_file(path) or (info.mode is not None and not info.mode & 0o444):
        return None
    data = jsonio.loads(home.read_bytes(path).decode("utf-8-sig"))
    return data if isinstance(data, dict) else None


# The startup prune asks the store that owns the key, so only a key this home owns is proved by this home's
# rows (v0.22.6 gateway/session_persistence.py:168-203; v1.0.2 :274-345). A secondary is served by a
# multiplexing process and owns ``agent:<its name>:`` alone. A launch home owns ``agent:main:`` and keys
# without a namespace; a named one runs no multiplexer (launch: the named fatal guard), so its own name is
# its store's too. The namespace is v1.0.2 persistence/core/keys.py:13-18.
# Original: the key-owner rule restricted to what the represented process proves.
def _owned(home: HomeView, process: HomeView, route: str) -> bool:
    head, _, rest = route.partition(":")
    name = "main~" if home.profile == "main" else home.profile
    if process.id != home.id:
        return head == "agent" and rest.startswith(f"{name}:")
    return head != "agent" or rest.startswith("main:") or (not home.is_root and rest.startswith(f"{name}:"))


# Original: the routing scope of a process with an ordinary, default sessions directory, else None.
def _scope(process: HomeView) -> str | None:
    folder = process.info("sessions", follow_symlinks=False)
    if folder is not None and (folder.kind != "dir" or (folder.mode is not None and not folder.mode & 0o111)):
        return None
    scope = process.location("sessions")
    config = _document(process, "gateway.json")
    return None if config is None or config.get("sessions_dir", scope) != scope else scope


# One index serves every home of the process: the launch home's store and sessions directory
# (v0.22.6 gateway/session_persistence.py:137-162,257-277; v1.0.2 gateway/session.py:945-953).
# v0.22.6 gateway/session_persistence.py:132-162,261-277,316-377,403-473; v1.0.2 :644-655,689-794,821-909.
# Original: prove the primary entry survives all conversions without staging any of them.
def current(db: Connection, state: State, route: str) -> str | None:
    process = serving_home(state)
    if process is None or not isinstance(route, str) or not route or not _owned(state.home, process, route):
        return None
    try:
        scope = _scope(process)
        if scope is None:
            return None
        rows = _rows(db, state, process, scope)
        if rows is None:
            return None
        sid = None
        # An exception outside the per-entry catch can end the entire DB load before this key.
        for key, raw in rows:
            parsed = _entry(jsonio.loads(raw), key, state.target)
            if parsed is None:
                return None
            if key == route:
                if sid is not None:
                    return None
                sid = parsed
        if sid is None:
            return None
        mirror = _document(process, "sessions/sessions.json")
        if mirror is None or (route in mirror and _entry(mirror[route], route, state.target) != sid):
            return None
    except (OSError, ValueError, TypeError, RecursionError):  # evidence that cannot be read proves nothing
        return None
    return sid


# Copied from hermes-agent v0.23.5 persistence/sqlite/gateway/_routes.py:62-101; changes: none.
# Identical: v0.22.6 and v0.23.1 hermes_state_mutation_retirement.py; from 0.23.6 the same text is built by
# route_retired_sql. The markers it reads are written by v0.23.5
# persistence/sqlite/conversation/_store/retirement.py:213-236.
_ROUTE_RETIRED_SQL = """(
    EXISTS (SELECT 1 FROM state_meta m
             WHERE m.key = :retired_prefix || json_extract(:entry, '$.session_id')
               AND (:ns = 'main' OR NOT CASE WHEN json_valid(m.value)
                                             THEN json_extract(m.value, '$.own') IS NOT NULL ELSE 0 END))
    OR EXISTS (SELECT 1 FROM state_meta f
                WHERE f.key = :fence_prefix || :ns || ':' || json_extract(:entry, '$.session_id')
                  AND NOT CASE WHEN json_valid(f.value)
                               THEN coalesce(json_extract(f.value, '$.expires')
                                             AND json_extract(f.value, '$.retired_at') < :now - :horizon, 0)
                               ELSE 0 END
                  AND (:ns != 'main' OR NOT EXISTS (
                          SELECT 1 FROM sessions s WHERE s.id = json_extract(:entry, '$.session_id')))))"""


# With route_namespace (v0.23.5 persistence/gateway/routing.py:62-65) and RETRY_HORIZON_S
# (persistence/authority/vocabulary.py:59). A store the statement cannot read raises: the route is unknown.
# Copied from hermes-agent v0.23.5 persistence/sqlite/gateway/routing.py:417-422; changes: clock passed in.
def _retired(db: Connection, route: str, session_id: object, now: float) -> bool:
    parts = route.split(":")
    namespace = parts[1] if len(parts) > 2 and parts[0] == "agent" and parts[1] else "main"
    return bool(db.execute("SELECT " + _ROUTE_RETIRED_SQL, {
        "entry": json.dumps({"session_id": session_id}), "ns": namespace, "now": now, "horizon": 7 * 86400,
        "retired_prefix": "gateway.retired_session.v1.", "fence_prefix": "gateway.retired_route.v1.",
    }).fetchone()[0])


# The checks of SessionEntry.from_dict and SessionSource.from_dict (v0.23.5 gateway/session.py:162-174,
# 601-642) that can fail, but for the platform: a failure other than these three types ends the whole load.
# ``release`` is the one whose platforms count. Its callers there, :430-438 (held) and :458-468 (rejected).
# Copied from hermes-agent v0.23.5 gateway/session_persistence.py:67-82; changes: verdict for all three.
def _loaded(data: object, release: str) -> bool | None:
    """The loader's verdict on one entry: True admitted, None held for its platform, False rejected."""
    if not isinstance(data, dict):
        return False
    origin = data.get("origin")
    try:
        if isinstance(origin, dict):
            origin["chat_id"]
        if _path_unsafe(data["session_id"], strict=True) or _path_unsafe(data["session_key"], strict=False):
            return False
        datetime.fromisoformat(data["created_at"])
        datetime.fromisoformat(data["updated_at"])
        dict(data.get("metadata") or {})
    except (ValueError, KeyError, TypeError):
        return False
    if not isinstance(origin, dict):
        return True
    label = origin.get("platform")
    if isinstance(label, str) and label.strip().lower() in ("api_server", "local"):
        return True
    if messaging_lane(label, release):
        return True
    # v0.23.0 has no _unparsed_routes: it rejects what no plugin can claim (gateway/config.py:244-249).
    if release == "0.23.0" and not isinstance(label, str):
        return False
    return None if data["session_id"] else False


# The index as the locked loader builds it (v0.23.5 gateway/session_persistence.py:367-379,412-428,470-495,
# 531-569): the rows of the launch scope, then the mirror for a key they neither admitted nor held, unless
# its session was retired. A row of any other scope is never read. An error the loader does not handle row
# by row ends its load, and what was loaded by then is unknown.
# Original: which conversation the route names, for a notice; None whenever that is not established.
def stored(
    db: Connection, home: HomeView, process: HomeView, route: object, release: str, now: float,
) -> str | None:
    """The session the launch scope's index names for ``route`` as ``release`` loads it, else None."""
    if not isinstance(route, str) or not route or not _owned(home, process, route):
        return None
    try:
        scope = _scope(process)
        if scope is None:
            return None
        if process.id != home.id:
            db = process.store_reader("state.db")
        have = sqlitex.columns(db, "gateway_routing").keys()
        if have and not have >= {"scope", "session_key", "entry_json"}:
            return None
        rows = db.execute(
            "SELECT session_key, entry_json FROM gateway_routing WHERE scope = ?", (scope,),
        ).fetchall() if have else []
        found = []
        for key, raw in rows:
            try:
                data = json.loads(raw)
            except ValueError:
                data = None
            verdict = _loaded(data, release)
            if key == route:
                found.append((verdict, data))
        if len(found) > 1:
            return None
        verdict, data = found[0] if found else (False, None)
        if verdict is False:
            mirror = _document(process, "sessions/sessions.json")
            if mirror is None or route.startswith("_") or route not in mirror:
                return None
            data = mirror[route]
            verdict = _loaded(data, release)
            if verdict and _retired(db, route, data["session_id"], now):
                return None
        if not verdict:  # the loader files an entry under its outer key; the embedded one is not compared
            return None
        sid = data["session_id"]
        return sid if isinstance(sid, str) and sid else None
    except (OSError, ValueError, TypeError, RecursionError, SQLiteError):
        return None


# Original: the index rows of one scope, from this home's open store or read-only from the launch home's.
def _rows(db: Connection, state: State, process: HomeView, scope: str) -> list[tuple] | None:
    if process.id == state.home.id:
        return _load(db, scope)
    try:
        return _load(process.store_reader("state.db"), scope) if process.store_exists("state.db") else None
    except DatabaseError:  # the launch home's store is another member's to report
        return None


# Original: None when the table lacks a column the tagged loader reads.
def _load(db: Connection, scope: str) -> list[tuple] | None:
    if not sqlitex.columns(db, "gateway_routing").keys() >= {"scope", "session_key", "entry_json"}:
        return None
    return db.execute(
        "SELECT session_key, entry_json FROM gateway_routing WHERE scope = ?", (scope,),
    ).fetchall()
