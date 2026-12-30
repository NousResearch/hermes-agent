"""The reverse migration: a sqlite-v2 store back to a fresh legacy ``state.db``.

The target is created by the legacy holder itself (``persistence.sqlite._holder.StoreHolder``, which runs main's
``_init_schema``), so its DDL, FTS layout, stamps and seeds are main's; then it is switched to ``journal_mode=DELETE``
and written by resumable steps on ``_runner.run`` with the ledger ``work.db`` beside it, so a kill mid-step rolls the
step back and a rerun resumes (``step_hook`` is the same seam as the forward steps). It ends in the journal mode main
chose when it created the file: WAL, unless the configuration, the folder or this SQLite rules it out.

Every conversation is read through the sqlite-v2 provider's own repositories (``_check_sides.Api``), never through the
forward migrator's work tables:

- ``conversations`` (chunked over the sqlite-v2 sessions in stored order): one legacy session row per session (its
  ``as_session_row()``: lineage, end, counters, usage, views, handoff and controller fields already derived), the
  prompt and tool pin content-addressed in ``system_prompts`` by the legacy hash rule; one legacy message row per
  stored row in log order (``read_transcript`` of ``ALL``: the cells re-encoded by the legacy encoders, the flag pair
  from the row's visibility, the legacy display identity recomputed, ``display_order`` left to main's trigger) with
  new ids; a branch's ``_fork_after_row_id`` moved to the new id of its last copied row.
- ``hosted``: the hosted-room rows into main's own hosted tables (created only when a row exists).
- ``usage``: ``'call'`` and ``'aux'`` entries summed into ``session_model_usage`` by the legacy key, ``first_seen``
  the earliest and ``last_seen`` the latest entry.
- ``state_meta``: the ``state_meta`` rows verbatim in rowid order, the store row and the per-session runtime keys
  (viewer close record, prompt refresh epoch), then the receipts that render back to a legacy key
  (``_ledgers.legacy_entries``).
- ``routes``: ``routes`` to ``gateway_routing`` in rowid order.
- ``admissions``: turns to ``session_admissions`` (``seq`` the ordinal where it is free store-wide, else the next
  free one, so each session keeps its order; the target the turn's session, ``lineage_json`` the target alone;
  ``transcript_mark`` the rebuilt id of the session's newest row at or below it, 0 when it has none, ``started_at``
  as stored; the table's
  ``sqlite_sequence`` at least ``store.admission_seq``, so later admissions stay above every carried boundary);
  ``admission_results`` (chunked) every result a turn or tombstone holds back to its ``gateway.admission.result.v1.``
  key; ``delegations`` back to ``async_delegations``.
- ``tool_attempts``: each attempt onto the rebuilt id of its request row (``w.idmap``).
- ``runtime``: the latest peer boundary per peer to ``conversation_generations``, the newest epoch to
  ``runtime_epoch``, each session's turn clock (``session_runtime.turn_started_at``) to its row, chat hygiene and
  backend heartbeats.
- ``runs``, ``subagents``, ``deliveries``, ``topics``: the row families the forward carries column for column
  (``_fwd_rows``) back to ``worker_executions`` and ``worker_receipts``, ``resumable_subagents``, the address-keyed
  ``delivery_obligations`` and the Telegram topic tables (the last two created only when a row exists).

A turn's delivery to a subscription, automations and chat labels have no legacy home: a store holding one is refused
(``unsupported``).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Optional

from persistence.conversation.sessions import SESSION_ROW_COLUMNS

from . import _ledgers as lg
from ._check_sides import Api, V2Side, with_seen
from ._fwd_ledgers import RESULT_CHUNK
from ._fwd_plan import FORK_AFTER
from ._fwd_rows import remapped_result
from ._runner import WORK_LEDGER_DDL, ChunkedStep, Ctx, Step, open_work, run

__all__ = [
    "ATTRIBUTION_COLUMNS", "CREATE_STEP", "STEPS", "attribution", "legacy_display_identity", "reverse_build",
    "unsupported",
]

CREATE_STEP = "create"
_PROFILE_EPOCH = "prompt_refresh.epoch"


def legacy_display_identity(row: dict[str, Any], first_by_uid: Optional[dict[Any, bytes]] = None) -> bytes:
    """The display identity main stores for a row with these cells; with ``first_by_uid`` (rows given in id order)
    a summary carrier takes its uid's first copy's identity, as main's display re-fold stores it."""
    from persistence.sqlite.conversation._store.messages import (
        _display_dedupe_key, _display_identity, _fold_summary_carrier)

    identity = _display_identity(_display_dedupe_key(None, row))  # ty: ignore[invalid-argument-type]  # holder unread
    return identity if first_by_uid is None else _fold_summary_carrier(row, identity, first_by_uid)


def _store_text(conn: sqlite3.Connection, text: Optional[str]) -> Optional[str]:
    from persistence.sqlite._holder import StoreHolder

    return StoreHolder._store_system_prompt(conn, text)


def _v2(ctx: Ctx) -> V2Side:
    return ctx.extra["v2"]


def _api(ctx: Ctx) -> Any:
    return ctx.extra["api"].v2


def _session_ids(ctx: Ctx) -> list[str]:
    if "ids" not in ctx.extra:
        ctx.extra["ids"] = _v2(ctx).session_ids()
    return ctx.extra["ids"]


def _columns(ctx: Ctx, table: str) -> frozenset[str]:
    key = f"columns:{table}"
    if key not in ctx.extra:
        ctx.extra[key] = frozenset(r[1] for r in ctx.conn.execute(f"PRAGMA main.table_info({table})"))
    return ctx.extra[key]


def _insert(conn: sqlite3.Connection, table: str, row: dict[str, Any]) -> int:
    columns = ", ".join(row)
    rowid = conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({', '.join('?' * len(row))})",
                         tuple(row.values())).lastrowid
    return int(rowid)  # ty: ignore[invalid-argument-type]  # an INSERT sets it


def _session_row(ctx: Ctx, record: Any) -> dict[str, Any]:
    row = record.as_session_row()
    out = {key: row[key] for key in SESSION_ROW_COLUMNS if key in _columns(ctx, "sessions")}
    out["system_prompt_hash"] = _store_text(ctx.conn, row["system_prompt"])
    out["system_prompt"] = None
    out["tool_names"] = _store_text(ctx.conn, row["tool_names"])
    return out


def _text_cell(value: Any) -> Any:
    """A decoded JSON cell back to the text the legacy column holds (text as is)."""
    if value is None or isinstance(value, (str, int, float)):
        return value
    return json.dumps(value)


def _message_row(ctx: Ctx, row: Any, first_by_uid: dict[Any, bytes], announced: set[Any]) -> dict[str, Any]:
    from persistence.sqlite.conversation._store.messages import _encode_content, _encode_display_metadata

    wire = row.as_wire_row()
    out = {key: value for key, value in wire.items() if key in _columns(ctx, "messages") and key != "id"}
    out["content"] = _encode_content(row.content)
    out["tool_calls"] = _text_cell(row.tool_calls)
    out["display_metadata"] = _encode_display_metadata(with_seen(row.display_metadata, int(row.id), announced))
    out["_compressed_summary"] = 1 if row.compressed_summary else 0
    out["display_identity"] = legacy_display_identity(out, first_by_uid)
    return out


def _fork_marker(ctx: Ctx, sid: str, config: Optional[str], ids: dict[int, int]) -> None:
    """Move the session's ``_fork_after_row_id`` (a sqlite-v2 message id) to the rebuilt id of its last row at or
    before it (0 when none)."""
    try:
        decoded = json.loads(config) if config else None
    except ValueError:
        return
    if not isinstance(decoded, dict):
        return
    fork = decoded.get(FORK_AFTER)
    if not isinstance(fork, int) or isinstance(fork, bool):
        return
    decoded[FORK_AFTER] = max((new for old, new in ids.items() if old <= fork), default=0)
    ctx.conn.execute("UPDATE sessions SET model_config = ? WHERE id = ?", (json.dumps(decoded), sid))


def _conversations_bounds(ctx: Ctx) -> tuple[int, int]:
    return 1, len(_session_ids(ctx))


def _prompt_steer(cells: dict[str, Any]) -> bool:
    """Whether legacy cells ``cells`` are a steer row holding the turn's prompt (no out-of-band marker in its
    content), which main's ``display_copy_order_sql`` ranks after every other row of its slot (main 00016e89fa0)."""
    from session_rules.turns import _STEER_MARKER_LEAD, STEER_DISPLAY_KIND

    content = cells.get("content")
    return (cells.get("display_kind") == STEER_DISPLAY_KIND
            and _STEER_MARKER_LEAD not in (content if isinstance(content, str) else ""))


def _link_hidden(rows: list[tuple[Any, dict[str, Any]]], ids: dict[int, int], shown: set[int], carried: set[int],
                 twins: dict[int, int], visible: list[tuple[int, dict[str, Any]]],
                 slot: dict[int, int]) -> list[tuple[int, dict[str, Any], bool]]:
    """Set in ``slot`` the slot of each row the display hides (see ``_slots``); the rows left for a later shown row are
    returned, ``(id, legacy cells, live)``."""
    from persistence import RowVisibility
    from persistence.sqlite.conversation._store.uid_projection import Group, _is_model_only, choose, is_occurrence

    from ._fwd_plan import DISPLAY_CELLS

    live_uids = {cells.get("message_uid") for _vid, cells in visible if cells.get("active")} - {None, ""}
    groups: dict[Any, Group] = {}
    for row, cells in rows:
        if is_occurrence(cells):
            new = ids[int(row.id)]
            groups.setdefault(cells["message_uid"], Group(first_id=new)).add(new, cells["timestamp"],
                                                                             bool(cells["active"]))
    first: dict[Any, int] = {}
    later: list[tuple[int, dict[str, Any], bool]] = []  # hidden rows linked to a later shown row, once slots are set
    for row, cells in rows:
        rid = int(row.id)
        if rid in shown or rid in carried or row.visibility is RowVisibility.REWOUND:
            continue
        if rid in twins:
            slot[rid] = twins[rid]
            continue
        key = tuple(cells.get(k) for k in DISPLAY_CELLS)
        live = row.visibility is RowVisibility.ACTIVE
        if not live and cells.get("message_uid") in live_uids:
            owner = first.setdefault(cells["message_uid"], rid)
            if owner != rid:
                slot[rid] = owner
            continue
        group = groups.get(cells["message_uid"]) if is_occurrence(cells) else None
        admitted = group is None or choose(group, ids[rid])[0]
        if not live and not admitted:
            continue
        winner = next((vid for vid, vcells in visible if tuple(vcells.get(k) for k in DISPLAY_CELLS) == key), None)
        if winner is None and live and _prompt_steer(cells):
            # Main's pick ranks a steer row holding the turn's prompt after every other row of its slot and
            # ``slot_sql`` keeps a steer's slot (00016e89fa0, 89fb4849ebd): the earlier shown row of its prompt.
            winner = next((vid for vid, vcells in visible if vid < rid and vcells.get("role") == cells.get("role")
                           and vcells.get("content") == cells.get("content")), None)
        if winner is None and live and admitted and not _is_model_only(cells.get("display_metadata")):
            carrier = next((vid for vid, vcells in visible if vid > rid and vcells.get("_compressed_summary")
                            and vcells.get("active") and vid not in slot), None)
            if carrier is not None:
                slot[carrier] = rid
                continue
        if winner is None:
            later.append((rid, cells, live))
            continue
        slot[rid] = winner
    return later


def _link_live_occurrences(rows: list[tuple[Any, dict[str, Any]]], painted: set[int], slot: dict[int, int]) -> None:
    """Link each live occurrence of ``painted`` (the shown rows and the carried live copies) into its uid's first
    occurrence's slot."""
    from persistence import RowVisibility
    from persistence.sqlite.conversation._store.uid_projection import is_occurrence

    from session_rules.turns import STEER_DISPLAY_KIND

    # A live occurrence sqlite-v2 shows, or the live copy of a pair the forward carried (a shown original whose display
    # edit names it), links into its uid's first occurrence's slot, as the source stored it: ``slot_sql`` keeps a live
    # occurrence at its own id whatever row of a uid it names, and a slot of its own above an archived copy of its
    # time would make it a later copy (``not_a_later_copy_sql``, main c187e96d5ca), dropped from its uid's rows.
    first_of: dict[Any, int] = {}
    for row, cells in rows:
        if is_occurrence(cells):
            first_of.setdefault(cells["message_uid"], int(row.id))
    for row, cells in rows:
        rid = int(row.id)
        if (row.visibility is RowVisibility.ACTIVE and rid in painted and is_occurrence(cells)
                and cells.get("display_kind") != STEER_DISPLAY_KIND and first_of[cells["message_uid"]] < rid):
            slot[rid] = first_of[cells["message_uid"]]


def _link_carried(rows: list[tuple[Any, dict[str, Any]]], carries: list[tuple[int, int]], carried: set[int],
                  slot: dict[int, int]) -> None:
    """Link each carried pair of ``carries`` (shown original, live copy) whose copy is in ``carried``."""
    from persistence import RowVisibility
    from persistence.sqlite.conversation._store.uid_projection import is_occurrence

    # A summary carrier or a copy of another uid is a row main paints at the original's place: a carrier back-slotted
    # into it (``slot_sql`` keeps a carrier's slot), else a replay the original forward-links to (its group paints at
    # its first archived link), the replay in its own slot (main 89fb4849ebd), else a row of a summary carrier's uid
    # linked into the carrier's slot (``slot_sql`` keeps an archived occurrence in a slot of its uid; 036 port-n4),
    # or a row of the original's own uid linked into its slot, archived or no occurrence (``slot_sql`` keeps such a row
    # in a slot of its uid; 036 port-loop: a later in-flight restatement).
    by_id = {int(row.id): cells for row, cells in rows}
    live = {int(row.id) for row, _cells in rows if row.visibility is RowVisibility.ACTIVE}
    for original, copy in carries:
        if copy not in carried:
            continue
        if by_id[copy].get("_compressed_summary"):
            slot[copy] = original
        elif by_id[copy].get("message_uid") != by_id[original].get("message_uid"):
            slot.pop(copy, None)
            slot[original] = copy
        elif by_id[original].get("_compressed_summary") or copy not in live or not is_occurrence(by_id[copy]):
            slot[copy] = original


def _link_later(later: list[tuple[int, dict[str, Any], bool]], by_id: dict[int, dict[str, Any]],
                visible: list[tuple[int, dict[str, Any]]], carries: list[tuple[int, int]], carried: set[int],
                slot: dict[int, int]) -> None:
    """Link the hidden rows ``_link_hidden`` left, once every other slot is set."""
    # Each hidden row left for a later shown row: the next one in display order (a shown row's place is its slot)
    # when it holds its own slot, main's pick there is that row itself, not another row the forward painted in it (a
    # forward link moves the slot to the hidden row's place and leaves such a row behind: review port-n4 R1 F1), and
    # main's pick prefers it (live first, then the newest), so its group paints at the hidden row's place with no
    # shown row between. Else a summary carrier links back into the nearest earlier slot whose pick main prefers over
    # it (``slot_sql`` keeps a carrier's slot), as the source stored it; else, as before, the next shown row of its
    # role main prefers.
    places = sorted((min(slot.get(vid, vid), vid), vid) for vid, _vcells in visible)
    # The row main's pick sees in a carried slot of the rebuilt store: the copy where the forward painted the slot with
    # another row (a carrier, a row of another uid, a row of a carrier's uid), each its own admitted row; a carried
    # pair's pick is its archived original, the live copy swapped in after (``uid_admit_sql``, ``resolve_uid_rows``).
    wins = {original: copy for original, copy in carries if copy in carried and (
        by_id[copy].get("_compressed_summary") or by_id[original].get("_compressed_summary")
        or by_id[copy].get("message_uid") != by_id[original].get("message_uid"))}
    linked: set[int] = set()

    def prefers(vid: int, rid: int, live: bool) -> bool:
        vid = wins.get(vid, vid)
        return bool(by_id[vid].get("active")) and (not live or vid > rid) or (not live and vid > rid)

    for rid, cells, live in later:
        place, vid = next(((p, v) for p, v in places if p > rid), (None, None))
        if vid is not None and place == vid and slot.get(vid, vid) == vid and vid not in wins and prefers(vid, rid, live):
            slot[rid] = vid
            linked.add(vid)
            continue
        if cells.get("_compressed_summary"):
            earlier = next(((p, v) for p, v in reversed(places) if p < rid and slot.get(p, p) == p and p not in linked
                            and prefers(v, rid, live)), None)
            if earlier is not None:
                slot[rid] = earlier[0]
                continue
        winner = next((vid for vid, vcells in visible if vid > rid and vcells.get("role") == cells.get("role")
                       and (vcells.get("active") or not live)), None)
        if winner is not None:
            slot[rid] = winner


def _slots(ctx: Ctx, sid: str, rows: list[tuple[Any, dict[str, Any]]], ids: dict[int, int]) -> None:
    """Each rebuilt row's ``display_order``, so main's display read (one row per slot, the live copy, else the
    newest) shows what the sqlite-v2 display read shows: a shown row holds its own slot; a prune twin (an ALL-only row
    there) the slot of the row it was pruned from, as main's in-place prune left it; a live or archived row the
    display hides, the slot of the earliest shown row with the same ``DISPLAY_CELLS``, else (a live steer row holding
    its turn's prompt, ``_prompt_steer``) the slot of the earlier shown row of that prompt, else of the next shown row
    in display order when it holds its own slot and main's pick prefers it (``slot_sql`` paints a forward link's group
    at its first archived link, main 89fb4849ebd, so a later shown row of its role, past other shown rows, would move
    to the hidden row's place: 036 port-n4), else of the next shown row of its role main's pick prefers. Main's uid projection (``uid_projection.slot_sql``) keeps a later slot
    only for an archived row and a summary carrier's slot always, so a hidden live row instead gives its own slot to
    the next live carrier, which shows at the hidden row's place (N2); only a live row main paints does (admitted by
    ``uid_admit_sql``, not model-only by ``DISPLAY_VISIBLE_SQL``): any other row's slot is no position, and a carrier
    there would vanish (port-proof attempt 3; review R1 F1). An archived row whose uid's live row is shown
    (a pair the forward did not carry) keeps its own slot when it is the uid's first occurrence and links into that
    slot otherwise: main admits only the first occurrence and shows the live row there (``uid_admit_sql``,
    ``resolve_uid_rows``; main c428737fbc8, 89fb4849ebd), so a slot shared with another row would lose the uid. A
    live occurrence shown, or the hidden live copy of a pair the forward carried, links into its uid's first
    occurrence's slot, as the source did: a slot of its own, above an archived copy of the same time, would make it a
    later copy (``not_a_later_copy_sql``, main c187e96d5ca), so main would show the original, or a uid's other live
    row alone, in the first occurrence's slot. Any
    other hidden archived occurrence main does not admit (``uid_projection.choose``) keeps its own slot, as the source
    stored it, never a later row's: main's ``slot_sql`` paints a slot at its earliest archived link, and a row it does
    not admit holds no place, so the later row would vanish (port-proof attempt 2). ``rows`` are ``(row, legacy
    cells)`` in log order."""
    from persistence import SessionId
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    from ..conversation._messages_rows import LIVE_CARRY_SLOT

    shown = {int(r.id) for r in _api(ctx).messages.read_transcript(SessionId(sid),
                                                                   TranscriptRead(view=TranscriptView.DISPLAY))}
    twins = {int(r[0]): int(r[1]) for r in _v2(ctx).table(
        "SELECT e.id, t.id FROM messages e JOIN messages t ON t.session_id = e.session_id AND t.seq = e.to_seq"
        " WHERE e.session_id = ? AND e.kind = 'edit' AND e.edit_op = 'prune_rewrite'", (sid,))}
    visible = [(int(row.id), cells) for row, cells in rows if int(row.id) in shown]
    # (shown original, live copy) of every display edit naming a copy (``carried_to``): the forward's carried pairs and
    # the rows main paints at another row's place (036 port-n3); each copy's slot is set by ``_link_carried``.
    carries = [(int(o), int(c)) for o, c in _v2(ctx).table(
        "SELECT o.id, CAST(p.body AS INTEGER) FROM messages e JOIN messages o ON o.session_id = e.session_id"
        " AND o.seq = e.from_seq JOIN parts p ON p.message_id = e.id AND p.ordinal = ? AND p.audience = 'display'"
        " WHERE e.session_id = ? AND e.kind = 'edit'", (LIVE_CARRY_SLOT, sid)) if int(o) in shown and int(c) in ids]
    carried = {copy for _original, copy in carries if copy not in shown}
    slot: dict[int, int] = {}
    later = _link_hidden(rows, ids, shown, carried, twins, visible, slot)
    _link_live_occurrences(rows, shown | carried, slot)
    _link_carried(rows, carries, carried, slot)
    _link_later(later, {int(row.id): cells for row, cells in rows}, visible, carries, carried, slot)
    for rid, new in ids.items():
        ctx.conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[slot.get(rid, rid)], new))


def _conversations(ctx: Ctx, lo: int, hi: int) -> dict[str, int]:
    from persistence import SessionId
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    api = _api(ctx)
    sessions = messages = 0
    for sid in _session_ids(ctx)[lo - 1:hi]:
        record = api.sessions.get(SessionId(sid))
        if record is None:
            raise RuntimeError(f"sqlite-v2 session {sid} does not read back")
        _insert(ctx.conn, "sessions", _session_row(ctx, record))
        sessions += 1
        first_by_uid: dict[Any, bytes] = {}
        announced = _v2(ctx).announced(sid)
        ids: dict[int, int] = {}
        written: list[tuple[Any, dict[str, Any]]] = []
        for row in api.messages.read_transcript(SessionId(sid), TranscriptRead(view=TranscriptView.ALL)):
            cells = _message_row(ctx, row, first_by_uid, announced)
            ids[int(row.id)] = _insert(ctx.conn, "messages", cells)
            written.append((row, cells))
            messages += 1
        _slots(ctx, sid, written, ids)
        ctx.conn.executemany("INSERT OR REPLACE INTO w.idmap (v2_id, legacy_id) VALUES (?, ?)", ids.items())
        _fork_marker(ctx, sid, record.model_config_json, ids)
    return {"sessions": sessions, "messages": messages}


def _hosted(ctx: Ctx) -> dict[str, int]:
    """The hosted-room rows into main's hosted tables (its plain layout, ``ensure_shared``), by the columns both hold;
    nothing is created when no hosted table holds a row."""
    from persistence.sqlite.gateway import _hosted_work

    from ..gateway._hosted_schema import TABLE_COLUMNS, ensure_shared

    v2, rows = _v2(ctx), 0
    present = [name for name in (*TABLE_COLUMNS, _hosted_work.SOURCE_TABLE)
               if v2.has_table(name) and v2.table(f'SELECT EXISTS(SELECT 1 FROM "{name}")')[0][0]]
    if not present:
        return {"hosted_room_rows": 0}
    ensure_shared(ctx.conn)
    if _hosted_work.SOURCE_TABLE in present:  # the tasks' work records, whose tables main creates on their own
        _hosted_work.initialize(ctx.conn)
    for name in present:
        target = {r[1] for r in ctx.conn.execute(f'PRAGMA main.table_info("{name}")')}
        data = v2.table(f'SELECT * FROM "{name}" ORDER BY rowid')
        columns = [c for c in data[0].keys() if c in target]
        names = ", ".join(f'"{c}"' for c in columns)
        ctx.conn.executemany(f'INSERT INTO main."{name}" ({names}) VALUES ({", ".join("?" * len(columns))})',
                             [tuple(row[c] for c in columns) for row in data])
        rows += len(data)
    return {"hosted_room_rows": rows}


#: ``session_model_usage`` columns in the order :func:`attribution` renders them.
ATTRIBUTION_COLUMNS = (
    "session_id", "model", "billing_provider", "billing_base_url", "billing_mode", "task", "api_call_count",
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
    "estimated_cost_usd", "actual_cost_usd", "cost_status", "cost_source", "first_seen", "last_seen")


def attribution(v2: V2Side) -> list[tuple]:
    """``session_model_usage`` as the usage ledger renders it back: the ``call`` and ``aux`` entries summed by the
    legacy key, each key's cost status and source from its newest entry; rows in :data:`ATTRIBUTION_COLUMNS` order."""
    rows = v2.table(
        "SELECT session_id AS sid, model, COALESCE(billing_provider, '') AS bp,"
        " COALESCE(billing_base_url, '') AS bu, COALESCE(billing_mode, '') AS bm, task,"
        " SUM(api_calls) AS calls, SUM(input_tokens) AS i, SUM(output_tokens) AS o, SUM(cache_read_tokens) AS cr,"
        " SUM(cache_write_tokens) AS cw, SUM(reasoning_tokens) AS r, COALESCE(SUM(estimated_cost_usd), 0) AS est,"
        " COALESCE(SUM(actual_cost_usd), 0) AS act, MIN(at) AS first, MAX(at) AS last, MAX(id) AS last_id"
        " FROM usage WHERE entry IN ('call', 'aux') AND model IS NOT NULL"
        " GROUP BY sid, model, bp, bu, bm, task ORDER BY MIN(id)")
    out = []
    for row in rows:
        status = v2.table("SELECT cost_status, cost_source FROM usage WHERE id = ?", (row["last_id"],))[0]
        out.append((row["sid"], row["model"], row["bp"], row["bu"], row["bm"], row["task"], row["calls"], row["i"],
                    row["o"], row["cr"], row["cw"], row["r"], row["est"], row["act"], status[0], status[1],
                    row["first"], row["last"]))
    return out


def _usage(ctx: Ctx) -> dict[str, int]:
    rows = attribution(_v2(ctx))
    ctx.conn.executemany(f"INSERT INTO session_model_usage ({', '.join(ATTRIBUTION_COLUMNS)})"
                         f" VALUES ({', '.join('?' * len(ATTRIBUTION_COLUMNS))})", rows)
    return {"usage_rows": len(rows)}


def _meta_entries(v2: V2Side) -> list[tuple[str, str]]:
    """Every legacy ``state_meta`` key the sqlite-v2 store holds, with its value: the door's rows first, in rowid
    order."""
    out = [(r[0], r[1]) for r in v2.table("SELECT key, value FROM state_meta ORDER BY rowid")]
    for store_id, created, generation, epoch in v2.table(
            "SELECT store_id, created_at, file_generation, prompt_refresh_epoch FROM store"):
        out += [("store_instance_id", store_id),
                ("store_created_at_utc", datetime.fromtimestamp(created, UTC).isoformat()),
                ("db_file_generation", generation)]
        if epoch:
            out.append((_PROFILE_EPOCH, str(epoch)))
    for sid, record, epoch in v2.table(
            "SELECT session_id, viewer_close_record, prompt_refresh_epoch FROM session_runtime ORDER BY session_id"):
        if record is not None:
            out.append((f"gateway.viewer_close.v1:{sid}", record))
        if epoch:
            out.append((f"prompt_refresh.epoch:{sid}", str(epoch)))
    door = frozenset(key for key, _value in out)
    out += list(lg.legacy_entries(v2.table(
        "SELECT key, kind, digest, result_json, principal_id, session_id, request_id, expiring, created_at"
        f" FROM receipts WHERE kind IN ({', '.join(repr(k) for k in lg.CARRIED_KINDS)}) ORDER BY created_at, key"),
        door))
    return out


def _state_meta(ctx: Ctx) -> dict[str, int]:
    entries = _meta_entries(_v2(ctx))
    for key, value in entries:
        ctx.conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)"
                         " ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))
    return {"state_meta": len(entries)}


def _routes(ctx: Ctx) -> dict[str, int]:
    rows = _v2(ctx).table("SELECT route_scope, session_key, entry_text, updated_at FROM routes ORDER BY rowid")
    ctx.conn.executemany("INSERT INTO gateway_routing (scope, session_key, entry_json, updated_at) VALUES (?, ?, ?, ?)",
                         [tuple(row) for row in rows])
    return {"routes": len(rows)}


def _runtime(ctx: Ctx) -> dict[str, int]:
    v2, conn = _v2(ctx), ctx.conn
    peers = v2.table("SELECT source, session_key, MAX(generation) FROM peer_boundaries GROUP BY source, session_key")
    conn.executemany("INSERT INTO conversation_generations (source, session_key, generation) VALUES (?, ?, ?)",
                     [tuple(row) for row in peers])
    epoch = v2.table("SELECT epoch, instance_id FROM epochs ORDER BY epoch DESC LIMIT 1")
    if epoch:
        conn.execute("INSERT OR REPLACE INTO runtime_epoch (singleton, epoch, instance_id) VALUES (1, ?, ?)",
                     tuple(epoch[0]))
    clocks = v2.table("SELECT turn_started_at, session_id FROM session_runtime WHERE turn_started_at IS NOT NULL")
    conn.executemany("UPDATE sessions SET turn_started_at = ? WHERE id = ?", [tuple(row) for row in clocks])
    hygiene = v2.table("SELECT session_key, failure_streak FROM hygiene_runtime")
    conn.executemany("INSERT INTO gateway_hygiene_state (session_key, failure_streak) VALUES (?, ?)",
                     [tuple(row) for row in hygiene])
    backends = v2.table("SELECT id, pid, started_at, last_heartbeat, profile, host FROM backends")
    conn.executemany("INSERT INTO gateway_heartbeats (backend_id, pid, started_at, last_heartbeat, profile, host)"
                     " VALUES (?, ?, ?, ?, ?, ?)", [tuple(row) for row in backends])
    return {"peers": len(peers), "epochs": len(epoch), "turn_clocks": len(clocks), "hygiene": len(hygiene),
            "backends": len(backends)}


def _admissions(ctx: Ctx) -> dict[str, int]:
    rows = _v2(ctx).table("SELECT * FROM turns ORDER BY ordinal, admitted_at, id")
    taken: set[int] = set()
    top = 0
    out = []
    for row in rows:
        seq = int(row["ordinal"])
        if seq in taken:           # sqlite-v2 numbers turns per session; legacy seq is store-wide
            seq = max(top, max(taken)) + 1
        taken.add(seq)
        top = max(top, seq)
        out.append((seq, row))
    for seq, row in sorted(out, key=lambda pair: pair[0]):
        target = row["session_id"]
        ctx.conn.execute(
            "INSERT INTO session_admissions (seq, admission_id, request_id, principal_id, target_session_id,"
            " lineage_json, payload_json, payload_digest, intent, status, outcome, owner_epoch, generation, started_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (seq, row["id"], row["request_id"], row["principal_id"], target, json.dumps([target]),
             row["payload_json"], row["payload_digest"], row["intent"], row["status"], row["outcome"],
             row["owner_epoch"], row["generation"], row["started_at"]))
    marks = [(_legacy_mark(ctx, row["session_id"], int(row["transcript_mark"])), row["id"])
             for row in rows if row["transcript_mark"] is not None]
    ctx.conn.executemany("UPDATE session_admissions SET transcript_mark = ? WHERE admission_id = ?", marks)
    high = int(_v2(ctx).table("SELECT admission_seq FROM store WHERE singleton = 1")[0][0])
    if high:
        ctx.conn.execute("INSERT OR IGNORE INTO sqlite_sequence (name, seq) SELECT 'session_admissions', 0"
                         " WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name = 'session_admissions')")
        ctx.conn.execute("UPDATE sqlite_sequence SET seq = MAX(seq, ?) WHERE name = 'session_admissions'", (high,))
    return {"admissions": len(rows), "transcript_marks": len(marks)}


def _legacy_mark(ctx: Ctx, session_id: str, mark: int) -> int:
    """The rebuilt id of ``session_id``'s newest row at or below the sqlite-v2 ``mark``, 0 when it has none."""
    found = _v2(ctx).table("SELECT id FROM messages WHERE session_id = ? AND id <= ? AND role IS NOT NULL"
                           " ORDER BY seq DESC LIMIT 1", (session_id, mark))
    return int(_legacy_ids(ctx, [int(found[0][0])]).get(int(found[0][0]), 0)) if found else 0


def _tool_attempts(ctx: Ctx) -> dict[str, int]:
    rows = _v2(ctx).table("SELECT message_id, call_uid, attempt_uid FROM tool_attempts ORDER BY 1, 2, 3")
    ids = _legacy_ids(ctx, sorted({int(r[0]) for r in rows}))
    ctx.conn.executemany("INSERT INTO tool_attempts (request_row, call_uid, attempt_uid) VALUES (?, ?, ?)",
                         [(ids[int(r[0])], r[1], r[2]) for r in rows])
    return {"tool_attempts": len(rows)}


def _results(ctx: Ctx) -> list[tuple[str, Optional[str], Optional[str]]]:
    """``(admission id, inline text, sha256)`` of every result a turn (in ordinal order) or a tombstone (in key
    order) holds."""
    if "results" not in ctx.extra:
        v2 = _v2(ctx)
        out = [(r[0], r[1], r[2]) for r in v2.table(
            "SELECT id, result_text, result_sha256 FROM turns WHERE result_text IS NOT NULL OR result_sha256 IS NOT NULL"
            " ORDER BY ordinal, id")]
        for key, text in v2.table("SELECT key, result_json FROM receipts WHERE kind = 'turn_tombstone' ORDER BY key"):
            record = lg.decoded(text) or {}
            if record.get("result_text") is not None or record.get("result_sha256"):
                out.append((key[len(lg.TOMBSTONE_KEY):], record.get("result_text"), record.get("result_sha256")))
        ctx.extra["results"] = out
    return ctx.extra["results"]


def _results_bounds(ctx: Ctx) -> tuple[int, int]:
    return 1, len(_results(ctx))


def _results_chunk(ctx: Ctx, lo: int, hi: int) -> dict[str, int]:
    n = 0
    with _v2(ctx).conn("payloads.db") as payloads:
        for admission_id, text, sha in _results(ctx)[lo - 1:hi]:
            if text is None:
                row = payloads.execute("SELECT data FROM payloads WHERE sha256 = ?", (sha,)).fetchone()
                if row is None:
                    continue
                text = bytes(row[0]).decode("utf-8", "surrogatepass")
            ctx.conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET"
                             " value = excluded.value", (lg.RESULT_PREFIX + admission_id, text))
            n += 1
    return {"admission_results": n}


def _delegations(ctx: Ctx) -> dict[str, int]:
    rows = _v2(ctx).table("SELECT * FROM delegations ORDER BY id")
    ctx.conn.executemany(
        "INSERT INTO async_delegations (delegation_id, origin_session, origin_ui_session_id, parent_session_id, state,"
        " dispatched_at, completed_at, updated_at, event_json, result_json, delivery_state, delivery_attempts,"
        " delivered_at, owner_pid, owner_started_at, task_json, owner_execution_id, delivery_claim,"
        " delivery_claimed_at, origin_session_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r["id"], r["origin_route"], r["origin_ui_session_id"], r["parent_session_id"], r["state"],
          r["dispatched_at"], r["completed_at"], r["updated_at"], r["event_text"], r["result_text"],
          r["delivery_state"], r["delivery_attempts"], r["delivered_at"], r["owner_pid"], r["owner_started_at"],
          r["task_text"], r["owner_run_id"], r["delivery_claim"], r["delivery_claimed_at"], r["origin_session_id"])
         for r in rows])
    return {"delegations": len(rows)}


def _payload_text(ctx: Ctx, sha: str) -> Optional[str]:
    with _v2(ctx).conn("payloads.db") as payloads:
        row = payloads.execute("SELECT data FROM payloads WHERE sha256 = ?", (sha,)).fetchone()
    return None if row is None else bytes(row[0]).decode("utf-8", "surrogatepass")


def _legacy_ids(ctx: Ctx, ids: list[int]) -> dict[int, int]:
    """sqlite-v2 message ids -> the ids of the legacy rows ``conversations`` rebuilt them as (``w.idmap``)."""
    out: dict[int, int] = {}
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        out.update(ctx.conn.execute(f"SELECT v2_id, legacy_id FROM w.idmap WHERE v2_id IN ({', '.join('?' * len(chunk))})",
                                    chunk).fetchall())
    return out


def _runs(ctx: Ctx) -> dict[str, int]:
    """``runs`` back to ``worker_executions`` (the run's session)
    and ``run_receipts`` to ``worker_receipts`` (a spilled result read back from payloads.db, the message ids it names
    moved to the rebuilt rows)."""
    v2 = _v2(ctx)
    runs = v2.table("SELECT id, session_id, kind, owner_epoch, generation, status, adoption_digest, last_sequence"
                    " FROM runs WHERE session_id IS NOT NULL ORDER BY id")
    ctx.conn.executemany("INSERT INTO worker_executions (execution_id, session_id, kind, owner_epoch, generation,"
                         " status, adoption_digest, last_sequence) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         [tuple(r) for r in runs])
    receipts = 0
    with v2.conn() as source:  # one receipt at a time: a history of large results never sits in memory whole
        for run_id, sequence, digest, text, sha in source.execute(
                "SELECT run_id, sequence, payload_digest, result_text, result_sha256 FROM run_receipts"
                " ORDER BY run_id, sequence"):
            if text is None and (text := _payload_text(ctx, sha)) is None:
                raise RuntimeError(f"run receipt {run_id}#{sequence} names a payload payloads.db lacks")
            text = remapped_result(text, lambda ids: _legacy_ids(ctx, ids))
            ctx.conn.execute("INSERT INTO worker_receipts (execution_id, sequence, payload_digest, result_json)"
                             " VALUES (?, ?, ?, ?)", (run_id, sequence, digest, text))
            receipts += 1
    return {"runs": len(runs), "run_receipts": receipts}


def _subagents(ctx: Ctx) -> dict[str, int]:
    rows = _v2(ctx).table("SELECT id, state, pinned, stop_cause, owner_pid, owner_started_at, record_text,"
                          " created_at, updated_at, expires_at FROM subagents ORDER BY id")
    ctx.conn.executemany("INSERT INTO resumable_subagents (subagent_id, state, pinned, stop_cause, owner_pid,"
                         " owner_started_at, record_json, created_at, updated_at, expires_at)"
                         " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [tuple(r) for r in rows])
    return {"subagents": len(rows)}


def _deliveries(ctx: Ctx) -> dict[str, int]:
    """The address-keyed ``deliveries`` rows back to ``delivery_obligations`` (main's own table, created only when a
    row exists; ``sending`` is legacy's ``attempting``)."""
    from persistence.sqlite.gateway._delivery_ledger import _ensure_obligations_table

    from ._fwd_rows import OBLIGATION_STATE

    rows = _v2(ctx).table("SELECT id, session_key, platform, chat_id, thread_id, content, state, attempts, created_at,"
                          " updated_at, owner_pid, owner_started_at, last_error, adapter_profile, routing_metadata"
                          " FROM deliveries WHERE platform IS NOT NULL ORDER BY id")
    if not rows:
        return {"obligations": 0}
    _ensure_obligations_table(ctx.conn)
    legacy_state = {new: old for old, new in OBLIGATION_STATE.items()}
    ctx.conn.executemany(
        "INSERT INTO delivery_obligations (obligation_id, session_key, platform, chat_id, thread_id, content, state,"
        " attempts, created_at, updated_at, owner_pid, owner_started_at, last_error, adapter_profile, routing_metadata)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(*tuple(r)[:6], legacy_state[r["state"]], *tuple(r)[7:]) for r in rows])
    return {"obligations": len(rows)}


def _topics(ctx: Ctx) -> dict[str, int]:
    """``topic_modes`` and ``topic_bindings`` back to main's Telegram topic tables at their current schema (created,
    with their indexes, only when a row exists)."""
    from persistence.sqlite.gateway._routes import _TOPIC_TABLES

    v2 = _v2(ctx)
    modes = v2.table("SELECT profile_name, chat_id, user_id, enabled, activated_at, updated_at, has_topics_enabled,"
                     " allows_users_to_create_topics, capability_checked_at, intro_message_id, pinned_message_id"
                     " FROM topic_modes ORDER BY profile_name, chat_id")
    bindings = v2.table("SELECT profile_name, chat_id, thread_id, user_id, session_key, session_id, managed_mode,"
                        " linked_at, updated_at FROM topic_bindings ORDER BY profile_name, chat_id, thread_id")
    if not modes and not bindings:
        return {"topic_modes": 0, "topic_bindings": 0}
    for (table, columns, ddl), rows in zip(_TOPIC_TABLES, (modes, bindings)):
        ctx.conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ({ddl})")
        ctx.conn.executemany(f"INSERT INTO {table} ({columns}) VALUES ({', '.join('?' * len(columns.split(',')))})",
                             [tuple(r) for r in rows])
    ctx.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_telegram_dm_topic_bindings_session"
                     " ON telegram_dm_topic_bindings(session_id)")
    ctx.conn.execute("CREATE INDEX IF NOT EXISTS idx_telegram_dm_topic_bindings_user"
                     " ON telegram_dm_topic_bindings(profile_name, user_id, chat_id)")
    return {"topic_modes": len(modes), "topic_bindings": len(bindings)}


STEPS: list[Step | ChunkedStep] = [
    ChunkedStep("conversations", _conversations_bounds, _conversations),
    Step("hosted", _hosted),
    Step("usage", _usage),
    Step("state_meta", _state_meta),
    Step("routes", _routes),
    Step("runtime", _runtime),
    Step("tool_attempts", _tool_attempts),
    Step("admissions", _admissions),
    ChunkedStep("admission_results", _results_bounds, _results_chunk, RESULT_CHUNK),
    Step("delegations", _delegations),
    Step("runs", _runs),
    Step("subagents", _subagents),
    Step("deliveries", _deliveries),
    Step("topics", _topics),
]


# sqlite-v2 table -> (family name, the rows of it no reverse step carries).
_UNCARRIED = {
    "deliveries": ("deliveries", "platform IS NULL"),
    "subscriptions": ("deliveries", "true"),
    "automations": ("automations", "true"),
    "chat_labels": ("chat_labels", "true"),
    "runs": ("runs_without_session", "session_id IS NULL"),
}


def unsupported(v2: V2Side) -> list[str]:
    """The non-empty sqlite-v2 families the reverse does not carry: rows no step reads and receipt kinds with no
    legacy rendering."""
    out = [family for table, (family, where) in _UNCARRIED.items()
           if v2.has_table(table) and v2.table(f'SELECT EXISTS(SELECT 1 FROM "{table}" WHERE {where})')[0][0]]
    out += [f"receipts:{kind}" for (kind,) in v2.table(
        f"SELECT DISTINCT kind FROM receipts WHERE kind NOT IN ({', '.join(repr(k) for k in lg.CARRIED_KINDS)})")]
    return sorted(set(out))


#: (body table, the prefix cell naming a row of it): the bodies the forward's C0 requires (``_checks._prefix_bodies``).
_BODIES = (("prefix_prompts", "system_prompt_sha256"), ("prefix_tools", "tools_sha256"))


def missing_body(v2: V2Side) -> Optional[dict[str, Any]]:
    """The first prefix (body tables in order, prefixes in key order) naming a body hash its body table does not hold:
    the table, the prefix key, the body hash, the sessions whose rows name that prefix and how many distinct prefixes
    name a missing body in all, read in one transaction; None when every body is held. The reverse would rebuild those
    sessions without it."""
    found, named = None, set()
    with v2.conn() as conn:
        conn.execute("BEGIN")
        for table, cell in _BODIES:
            rows = conn.execute(f"SELECT x.sha256, x.{cell} FROM prefixes x WHERE x.{cell} IS NOT NULL AND NOT EXISTS "
                                f"(SELECT 1 FROM {table} b WHERE b.sha256 = x.{cell}) ORDER BY x.sha256").fetchall()
            named.update(r[0] for r in rows)
            if rows and found is None:
                found = {"table": table, "prefix": rows[0][0], "body": rows[0][1]}
        if found is not None:
            found["sessions"] = [r[0] for r in conn.execute(
                "SELECT DISTINCT session_id FROM messages WHERE prefix_sha256 = ? ORDER BY session_id",
                (found["prefix"],))]
            found["prefixes"] = len(named)
        conn.execute("COMMIT")
    return found


def _created(work: Path) -> bool:
    if not work.exists():
        return False
    with closing(open_work(work)) as conn:
        row = conn.execute("SELECT 1 FROM steps WHERE name = ? AND status = 'done'", (CREATE_STEP,)).fetchone()
    return row is not None


def _legacy_open(target: Path) -> None:
    """One writable open and close by main's legacy holder (creates and stamps a missing file)."""
    from persistence.sqlite._holder import StoreHolder

    StoreHolder(target).close()


def _create(target: Path, work: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(f"{target}{suffix}").unlink(missing_ok=True)
    _legacy_open(target)
    with closing(sqlite3.connect(str(target), isolation_level=None)) as conn:
        wal = conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"  # main's choice for a new file here
        conn.execute("PRAGMA journal_mode = DELETE")
    with closing(open_work(work)) as conn:
        conn.execute("INSERT INTO steps(name, status, finished, counts) VALUES (?, 'done', 0, ?)"
                     " ON CONFLICT(name) DO UPDATE SET status = 'done', counts = excluded.counts",
                     (CREATE_STEP, json.dumps({"wal": int(wal)})))


def _connect(target: Path, work: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(target), isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("ATTACH DATABASE ? AS w", (str(work),))
    for schema in ("main", "w"):
        conn.execute(f"PRAGMA {schema}.journal_mode = DELETE")
        conn.execute(f"PRAGMA {schema}.synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executescript(WORK_LEDGER_DDL)
    conn.execute("CREATE TABLE IF NOT EXISTS w.idmap (v2_id INTEGER PRIMARY KEY, legacy_id INTEGER NOT NULL)")
    return conn


def reverse_build(v2_dir: Path, target: Path, *, now: float, chunk: int = 20_000,
                  progress: Callable[[dict[str, Any]], None] = lambda _r: None) -> dict[str, Any]:
    """Write the legacy file ``target`` from the sqlite-v2 files in ``v2_dir``; resumable. Returns the step
    counts."""
    v2_dir, target = Path(v2_dir), Path(target)
    work = target.parent / "work.db"
    if not _created(work):
        _create(target, work)
    v2 = V2Side(v2_dir)
    with ExitStack() as stack, closing(_connect(target, work)) as conn:
        api = Api(target, v2.state_db, stack)
        records = run(Ctx(conn, now, chunk, extra={"v2": v2, "api": api}), list(STEPS), progress)
        totals: dict[str, Any] = {}
        for (counts,) in conn.execute("SELECT counts FROM w.steps WHERE counts IS NOT NULL"):
            for key, value in json.loads(counts).items():
                totals[key] = totals.get(key, 0) + value
    if totals["wal"]:
        with closing(sqlite3.connect(str(target), isolation_level=None)) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
    _legacy_open(target)
    totals["steps"] = [record["step"] for record in records if not record.get("skipped")]
    return totals
