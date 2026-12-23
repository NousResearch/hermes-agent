"""Free a superseded canonical title, never create its replacement (G09/G10).

Class (a): after receipt release, before local adoption, on a represented gateway start
(v0.22.6 gateway/session_authority.py:1522-1530, v0.23.1 :1464-1472, v0.23.6 :1573-1582,
v1.0.2 :1887-1896). The Bots roster and delivery lookup stop finding this history by canonical
name; session lists now see a visible user title (gateway/session_bot.py v0.22.6:248-253,
v1.0.2:254-260). A collision escapes initialization, not a reason to pick another name.

Proof subset: an ordinary sessions directory of the serving process and a key this home owns. The
runner captures ONE routing home before building authorities and passes each home's own store with
that one index (v1.0.2 gateway/session.py:945-953, gateway/run_runtime.py:203-212,
gateway/session_authority.py:1885-1890), so a served secondary's route is read from the launch
home's store and mirror, read-only, and the rename lands in the secondary's.
_entry_locked forces the locked load (gateway/session_persistence.py
v0.22.6:266-277,316-377,403-473; v0.23.6:367-378,412-504,531-603; v1.0.2:644-655,689-794,821-909).
Require an unambiguous parseable primary scope, no disagreeing mirror copy, and a live existing
route target without a retirement marker. Normalization preserves its ID, import fills holes only,
origin repair changes only origin, retirement stripping affects the mirror, and only non-NULL
end_reason reaches receipt repoint, captured-owner restore, reset, reopen or prune. No routing writes.
Leave custom/ambiguous scopes, unreadable or conflicting mirrors, mirror-only, held, malformed,
missing and ended routes, unresolved handoffs, ambiguous titles and ancestry to Hermes. Require
no compression parent above the holder and no possible path from the routed ID back to it:
lineage's first-child selection or singleton fallback cannot then make these roots equal.

All carriers retain the same boot check on title, creation source, current label and tip route
(gateway/session_bot.py v0.22.6 and v0.23.1:248-273; v0.23.3 and v0.23.6:251-277; v1.0.2:254-280).
Retry is conditional: deliberate archives drop out at 0.23.1 (hermes_state_titles.py:244-264),
worker tips narrow at 0.23.6, and a skipped rename can be lost for yuanbao at 0.23.1 or dingtalk,
feishu, qqbot, wecom, wecom_callback, weixin at 0.23.6 (gateway/config.py:217-268 and :223-307,
respectively), including formerly bundled manifest aliases. Never guess a registration.
"""

import sqlite3
from collections.abc import Callable

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib import jsonio, sqlitex
from hermes_upgrade.passes.owner_boot_memory import (
    POLICY_PREFIX,
    State,
    chain_step_sql,
    messaging_lane,
    walk_chain,
)

from . import routing

# Copied from hermes-agent v0.22.6 hermes_state_local_migration.py:16-16; changes: formatting.
_LOCAL = frozenset({"cli", "tui", "gui", "desktop", "oneshot", "tool", "acp"})
# Copied from hermes-agent v0.23.1 hermes_state_common.py:195-195; changes: shortened name.
_RECOVERABLE = ("agent_close", "ws_orphan_reap", "superseded_by_resume", "startup_orphan_reap")
# Copied from hermes-agent v0.22.6 hermes_state.py:1611-1611; changes: none.
MAX_TITLE_LENGTH = 100
# Copied from hermes-agent v0.22.6 hermes_state_common.py:24-24; changes: none.
TITLE_SOURCE_USER = "user"
# Copied from hermes-agent v0.22.6 hermes_state_mutation_retirement.py:9-9; changes: private name.
_RETIRED = "gateway.retired_session.v1."
_NEEDED = {
    "id", "title", "title_source", "hidden", "created_source", "source", "session_key", "parent_session_id",
    "end_reason", "ended_at", "started_at", "last_activity_at", "model_config",
}


# v0.22.6 hermes_state_compression.py:908-946;
# v1.0.2 persistence/sqlite/conversation/_store/compression.py:741-782.
# Original: overapproximate possible ancestors; forks and sibling selection can only shorten this path.
def _distinct(db: sqlite3.Connection, sid: str, root: str) -> bool:
    seen = set()
    while sid:
        if sid == root or sid in seen:
            return False
        row = db.execute("SELECT parent_session_id, end_reason FROM sessions WHERE id=?", (sid,)).fetchone()
        if row is None:
            return False
        if not seen:  # Only the entry itself must survive stale-route pruning.
            if row[1] is not None:
                return False
        elif row[1] != "compression":
            return True
        seen.add(sid)
        sid = row[0]
    return True


# v1.0.2 persistence/sqlite/gateway/_local_lineage.py:14-41,54-73.
# Original: G09 also protects a still-titled earlier segment of an unresolved handoff.
def _protected(db: sqlite3.Connection, chain: list[str], target: str) -> bool:
    for owner, raw, moved, label in db.execute(
        "SELECT substr(m.key, ?), m.value, s.id, s.source FROM state_meta m JOIN sessions s "
        "ON s.id = CAST(CASE WHEN json_valid(m.value) THEN json_extract(m.value,'$.entry.session_id') END "
        "AS TEXT) WHERE m.key GLOB ? AND s.session_key IS NOT NULL AND s.session_key IS NOT "
        "CASE WHEN json_valid(m.value) THEN json_extract(m.value,'$.route') END",
        (len(POLICY_PREFIX) + 1, POLICY_PREFIX + "*"),
    ):
        if messaging_lane(label, target) is not None:
            continue
        if owner in chain or moved in chain:
            return True
        try:
            lineage = jsonio.loads(raw).get("lineage")
        except (ValueError, RecursionError):
            return True
        if isinstance(lineage, list) and any(item in chain for item in lineage):
            return True
    return False


# ``lane`` is the wanted answer of the source check: True to rename, None for the residual of G09.
# v0.23.1 hermes_state_titles.py:17-24,244-264; v0.22.6 gateway/session_bot.py:248-273.
# Original: the title holder, its source, its compression chain and the key of the chain's tip.
def _holder(
    db: sqlite3.Connection, target: str, *, archive: bool, worker: bool, lane: bool | None,
) -> tuple[str, str, list[str], str] | None:
    columns = sqlitex.columns(db, "sessions").keys()
    if not columns >= _NEEDED or (archive and not columns >= {"archived", "auto_archived"}):
        return None
    flags = "archived, auto_archived" if archive else "0, 0"
    rows = db.execute(
        f"SELECT id, title, source, created_source, parent_session_id, {flags} "
        "FROM sessions WHERE title='Bot Chat'"
    ).fetchmany(2)
    if len(rows) != 1 or rows[0][1] != "Bot Chat":
        return None
    root, _, source, created, parent, archived, auto = rows[0]
    if not isinstance(root, str) or not root or created not in _LOCAL:
        return None
    if messaging_lane(source, target) is not lane:
        return None
    if parent and db.execute("SELECT end_reason FROM sessions WHERE id=?", (parent,)).fetchone() in (
        None, ("compression",),
    ):
        return None
    if not (
        sqlitex.columns(db, "messages").keys() >= {"timestamp", "session_id"}
        and sqlitex.index_exists(db, "idx_messages_session")
        and sqlitex.columns(db, "state_meta").keys() >= {"key", "value"}
    ):
        return None
    chain = walk_chain(db, root, chain_step_sql(worker_guard=worker))
    tip = db.execute("SELECT session_key, end_reason FROM sessions WHERE id=?", (chain[-1],)).fetchone()
    if not tip or (archived and not auto and tip[1] not in _RECOVERABLE):
        return None
    return root, source, chain, tip[0]


# Copied from hermes-agent v1.0.2 gateway/session_bot.py:254-280; changes: prove route and roots.
def candidate(db: sqlite3.Connection, state: State, *, archive: bool, worker: bool) -> tuple[str, str] | None:
    found = _holder(db, state.target, archive=archive, worker=worker, lane=True)
    if found is None:
        return None
    root, source, chain, route = found
    sid = routing.current(db, state, route)
    if not sid or not _distinct(db, sid, root):
        return None
    if db.execute("SELECT 1 FROM state_meta WHERE key=?", (_RETIRED + sid,)).fetchone():
        return None
    if _protected(db, chain, state.target):
        return None
    return root, source


# A label that was a lane when this routine was introduced and needs a plugin's registration since (yuanbao
# at 0.23.1, the six extracted lanes at 0.23.6): this target's boot no longer accepts it. A label no
# carried release ever had is not "no longer" anything. Reported only where the launch scope's index names
# another live conversation for the lane; an unresolved route supports no statement. An unresolved receipt
# of the same conversation is ``gateway-lane-identity``'s own entry already. The index is read as the last
# release that still handled the lane loads it (0.23.5 for the six extracted lanes); ``now`` is the start's
# clock, for the retirement fences that age out.
# Original: PASSES.md section 4 ``gateway-lane-title`` (G09), the title-only residual.
def unresolved_title(
    db: sqlite3.Connection, home: HomeView, serving: Callable[[], HomeView | None], target: str, now: float,
) -> str | None:
    """The canonical title's holder when only its lane's lost registration keeps it from being displaced."""
    at = RELEASES.index(target)
    found = _holder(
        db, target, archive=at >= RELEASES.index("0.23.1"), worker=at >= RELEASES.index("0.23.6"), lane=None,
    )
    if found is None or messaging_lane(found[1], "0.22.6") is not True or _protected(db, found[2], target):
        return None
    root, source, _, route = found
    handled = next(r for r in reversed(RELEASES[:at]) if messaging_lane(source, r))
    process = serving()
    sid = process and routing.stored(db, home, process, route, handled, now)
    return root if sid and _distinct(db, sid, root) else None


# v1.0.2 persistence/sqlite/conversation/sessions.py:534-541; gateway/session_authority.py:1889-1890.
# Copied from hermes-agent v0.22.6 gateway/session_bot.py:322-335; changes: pass transaction, stop on error.
def run(db: sqlite3.Connection, state: State, *, archive: bool, worker: bool) -> None:
    try:
        found = candidate(db, state, archive=archive, worker=worker)
        if found is None:
            return
        sid, source = found
        label = "API" if source in ("", "api_server", "bot_peer_dm") else source
        name = f"Bot Chat ({label} {sid})"
        if len(name) > MAX_TITLE_LENGTH:
            name = name[:MAX_TITLE_LENGTH - 2] + "…)"
        db.execute(
            "UPDATE sessions SET title=?, title_source=?, hidden=0 WHERE id=? AND title='Bot Chat'",
            (name, TITLE_SOURCE_USER, sid),
        )
    except sqlite3.Error:
        state.stop("G10", "Could not displace the superseded Bot Chat title.")
