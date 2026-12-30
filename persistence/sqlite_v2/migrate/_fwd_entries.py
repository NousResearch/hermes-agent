"""Forward steps that write the planned entries with their parts, set-based, and carry reactions.

``entries`` runs in chunks over ``w.ent.ent_id``; each chunk is three ``INSERT ... SELECT`` statements:

1. the ``messages`` entries (rows, covers, edits and prefix entries) straight from ``w.ent`` and the legacy rows;
2. every part of the chunk into ``temp.chunk_parts``, the legacy cells encoded in SQL to the provider's slot layout
   (``conversation/_parts.py``): content (``plain``, ``json`` for structured
   content behind the legacy ``\\x00json:`` marker, ``null``) or a ``tool_result`` with its call, the text slots
   (display metadata is ordinal 7, kind ``annotation``, format ``json``, audience ``display``), the role and tool-field
   annotations, the summary flag, one ``tool_call`` part per call (ordinal 100 + i) or the raw text at ordinal 99. A
   prune twin's ``prune_rewrite`` edit carries the owned slots of the version after it (``UNSET`` for a slot that
   version lacks) and its calls, as the provider's own prune rewrite does;
3. every body over ``SPILL_BYTES`` UTF-8 bytes into ``pl.payloads`` (content-addressed), then the parts, a spilled body
   keeping its first ``PREVIEW_CHARS`` characters inline and naming the payload.

A tool call names its own seq; a tool result the newest earlier call with its pairing key in the session
(``w.calls``), else its own. ``reactions`` mirrors the reactions a row's display metadata lists into the ledger, as
the provider's append does (the metadata keeps the list whole).
Every stamp is the run clock or a legacy time, so a rerun writes the same bytes.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..conversation._messages_rows import reaction_epoch
from ..conversation._parts import (
    CONTENT_SLOT, OWNED_SLOTS, PREVIEW_CHARS, RAW_TOOL_CALLS_SLOT, ROLE_SLOT, SHOWN_ABSORBED_SLOT, SHOWN_ARCHIVED_SLOT,
    SHOWN_UID_SLOT, SPILL_BYTES, SUMMARY_SLOT, TOOL_CALL_BASE, TOOL_FIELDS_SLOT, UNSET)
from ._fwd_plan import call_id_sql, split_id_sql
from ._runner import Ctx

__all__ = ["CHUNK_PARTS_DDL", "entries_bounds", "entries_chunk", "parts_select", "step_reactions"]

_ROLES = "('system', 'user', 'assistant', 'tool')"
_EFFECTS = "('none', 'unknown', 'committed')"
# (ordinal, legacy column, part kind, format, audience) of the cells stored as one text part each, but content.
_TEXT_SLOTS = (
    (0, "reasoning", "reasoning", "plain", "all"),
    (1, "reasoning_content", "reasoning", "reasoning_content", "all"),
    (2, "reasoning_details", "reasoning", "openrouter.reasoning_details", "all"),
    (3, "codex_reasoning_items", "provider_item", "codex.reasoning_items", "all"),
    (5, "api_content", "text", "plain", "model"),
    (6, "codex_message_items", "provider_item", "codex.message_items", "all"),
    (7, "display_metadata", "annotation", "json", "display"),
    (8, "display_kind", "annotation", "hermes.display_kind", "display"),
    (10, "platform_message_id", "annotation", "hermes.platform_message_id", "all"),
    (12, "tool_call_uids", "annotation", "hermes.tool_call_uids", "all"),
    (13, "tool_call_uid", "annotation", "hermes.tool_call_uid", "all"),
    (14, "absorbed_message_uids", "annotation", "hermes.absorbed_message_uids", "all"),
)

CHUNK_PARTS_DDL = ("CREATE TEMP TABLE IF NOT EXISTS chunk_parts(message_id INTEGER NOT NULL, ordinal INTEGER NOT NULL,"
                   " kind TEXT NOT NULL, format TEXT NOT NULL, audience TEXT NOT NULL, call_id TEXT, call_seq INTEGER,"
                   " tool_name TEXT, effect TEXT, body TEXT NOT NULL, PRIMARY KEY (message_id, ordinal))")

# The legacy content cell: NULL, structured content behind the marker (JSON text after it), or text. The marker leads
# with a NUL, which SQLite's text functions do not handle, so it is matched and cut on the cell's bytes.
_JSON_BODY = "CAST(substr(CAST(m.content AS BLOB), 7) AS TEXT)"
_IS_JSON = f"(substr(CAST(m.content AS BLOB), 1, 6) = x'006a736f6e3a' AND json_valid({_JSON_BODY}))"
_JSON_TYPE = f"json_type({_JSON_BODY})"
_CONTENT_FORMAT = (f"CASE WHEN m.content IS NULL THEN 'null' WHEN {_IS_JSON} THEN CASE {_JSON_TYPE}"
                   f" WHEN 'object' THEN 'json' WHEN 'array' THEN 'json' WHEN 'null' THEN 'null' ELSE 'plain' END"
                   f" ELSE 'plain' END")
_CONTENT_BODY = (f"CASE WHEN m.content IS NULL THEN '' WHEN {_IS_JSON} THEN CASE {_JSON_TYPE}"
                 f" WHEN 'object' THEN {_JSON_BODY} WHEN 'array' THEN {_JSON_BODY} WHEN 'null' THEN ''"
                 f" WHEN 'true' THEN '1' WHEN 'false' THEN '0'"
                 f" ELSE CAST(json_extract({_JSON_BODY}, '$') AS TEXT) END ELSE CAST(m.content AS TEXT) END")
_IS_RESULT = "(m.role = 'tool' AND typeof(m.tool_call_id) = 'text' AND m.tool_call_id <> '')"
_RESULT_SEQ = (f"COALESCE((SELECT MAX(cl.seq) FROM w.calls cl WHERE cl.sess = e.sess"
               f" AND cl.call_id = {split_id_sql('m.tool_call_id')} AND cl.seq < e.seq), e.seq)")
_CALLS_ARRAY = "(json_valid(m.tool_calls) AND json_type(m.tool_calls) = 'array' AND json_array_length(m.tool_calls) > 0)"


def _text(column: str) -> str:
    return f"CAST(m.{column} AS TEXT)"


def _tool_fields(m: str = "m") -> str:
    """The ``hermes.tool_fields`` JSON (``json.dumps`` spacing) of legacy row ``m``: the tool cells a
    ``tool_result`` part does not carry, NULL when none."""
    def item(key: str) -> str:
        return f"CASE WHEN {m}.{key} IS NOT NULL THEN ', \"{key}\": ' || json_quote({m}.{key}) ELSE '' END"
    plain = f"({item('tool_call_id')} || {item('tool_name')} || {item('effect_disposition')})"
    effect = (f"(CASE WHEN {m}.effect_disposition IS NOT NULL AND {m}.effect_disposition NOT IN {_EFFECTS}"
              f" THEN ', \"effect_disposition\": ' || json_quote({m}.effect_disposition) ELSE '' END)")
    fields = f"(CASE WHEN {_IS_RESULT.replace('m.', m + '.')} THEN {effect} ELSE {plain} END)"
    return f"CASE WHEN {fields} <> '' THEN '{{' || substr({fields}, 3) || '}}' END"


def _call_body() -> str:
    """One call as its JSON text (``j`` a ``json_each`` row of the calls array)."""
    return ("CASE WHEN j.type IN ('object', 'array') THEN j.value WHEN j.type = 'text' THEN json_quote(j.value)"
            " WHEN j.type IN ('true', 'false', 'null') THEN j.type ELSE CAST(j.value AS TEXT) END")


def _call_name() -> str:
    return ("CASE WHEN j.type != 'object' THEN NULL"
            " WHEN json_type(j.value, '$.function') = 'object' THEN"
            "   CASE WHEN json_type(j.value, '$.function.name') = 'text' THEN json_extract(j.value, '$.function.name') END"
            " WHEN json_type(j.value, '$.name') = 'text' THEN json_extract(j.value, '$.name') END")


def parts_select() -> str:
    """The ``SELECT`` of every part of the entries ``[?1, ?2]``, in ``temp.chunk_parts`` columns."""
    cols = "message_id, ordinal, kind, format, audience, call_id, call_seq, tool_name, effect, body"
    rows = "FROM w.ent e JOIN old.messages m ON m.id = e.src WHERE e.ent_id BETWEEN ?1 AND ?2"
    row = f"{rows} AND e.old_id IS NOT NULL"
    edit = f"{rows} AND e.edit_op = 'prune_rewrite'"
    both = f"{rows} AND (e.old_id IS NOT NULL OR e.edit_op = 'prune_rewrite')"
    owned = set(OWNED_SLOTS)
    content_audience = (f"CASE WHEN e.hide_display = 1 THEN 'model'"
                        f" WHEN m.api_content IS NOT NULL AND {_text('api_content')} IS NOT ({_CONTENT_BODY})"
                        f" THEN 'display' ELSE 'all' END")
    out = [f"""SELECT e.ent_id, {CONTENT_SLOT}, CASE WHEN {_IS_RESULT} THEN 'tool_result' ELSE 'text' END,
                      {_CONTENT_FORMAT}, {content_audience},
                      CASE WHEN {_IS_RESULT} THEN m.tool_call_id END, CASE WHEN {_IS_RESULT} THEN {_RESULT_SEQ} END,
                      CASE WHEN {_IS_RESULT} THEN m.tool_name END,
                      CASE WHEN {_IS_RESULT} AND m.effect_disposition IN {_EFFECTS} THEN m.effect_disposition END,
                      {_CONTENT_BODY} {both}"""]
    for ordinal, column, kind, fmt, audience in _TEXT_SLOTS:
        body, present = _text(column), f"m.{column} IS NOT NULL"
        out.append(f"SELECT e.ent_id, {ordinal}, '{kind}', '{fmt}', '{audience}', NULL, NULL, NULL, NULL, {body}"
                   f" {both if ordinal in owned else row} AND {present}")
    out.append(f"SELECT e.ent_id, {ROLE_SLOT}, 'annotation', 'hermes.role', 'display', NULL, NULL, NULL, NULL,"
               f" CAST(m.role AS TEXT) {row} AND m.role NOT IN {_ROLES}")
    fields = _tool_fields()
    out.append(f"SELECT e.ent_id, {TOOL_FIELDS_SLOT}, 'annotation', 'hermes.tool_fields', 'all', NULL, NULL, NULL,"
               f" NULL, {fields} {row} AND ({fields}) IS NOT NULL")
    out.append(f"SELECT e.ent_id, {SUMMARY_SLOT}, 'annotation', 'hermes.compressed_summary', 'all', NULL, NULL, NULL,"
               f" NULL, '1' {row} AND m._compressed_summary")
    out.append(f"SELECT e.ent_id, {TOOL_CALL_BASE} + CAST(j.key AS INTEGER), 'tool_call', 'json', 'all',"
               f" CASE WHEN j.type = 'object' THEN COALESCE({call_id_sql('j.value')}, 'missing:' || j.key)"
               f" ELSE 'missing:' || j.key END, e.seq, {_call_name()}, NULL, {_call_body()}"
               f" FROM w.ent e JOIN old.messages m ON m.id = e.src, json_each(m.tool_calls) j"
               f" WHERE e.ent_id BETWEEN ?1 AND ?2 AND (e.old_id IS NOT NULL OR e.edit_op = 'prune_rewrite')"
               f" AND {_CALLS_ARRAY}")
    out.append(f"SELECT e.ent_id, {RAW_TOOL_CALLS_SLOT}, 'provider_item', 'raw.tool_calls', 'all', NULL, NULL, NULL,"
               f" NULL, {_text('tool_calls')} {row} AND m.tool_calls IS NOT NULL AND NOT {_CALLS_ARRAY}")
    for ordinal in sorted(owned - {CONTENT_SLOT}):
        column = next(c for o, c, *_ in _TEXT_SLOTS if o == ordinal)
        absent = f"m.{column} IS NULL"
        out.append(f"SELECT e.ent_id, {ordinal}, 'annotation', '{UNSET}', 'all', NULL, NULL, NULL, NULL, ''"
                   f" {edit} AND ({absent})")
    out += _carry_parts(content_audience)
    return f"INSERT INTO temp.chunk_parts ({cols}) " + "\nUNION ALL ".join(out)


def _carry_parts(content_audience: str) -> list[str]:
    """The parts of a carried pair's ``display`` edit (``_fwd_plan._carry_edits``: ``a_old`` the owner, ``src`` the
    copy): the live-carry marker naming the copy's entry (ordinal 14, ``display``, as the provider's compaction writes
    it), then each cell of the copy that differs from the owner's, as the copy's own row stores it: its content (a
    tool result with its call), every text cell, its tool calls (all of them, as an edit replaces them) and its tool
    fields, ``UNSET`` where the copy lacks one the owner holds. Main shows the live copy itself in the owner's slot
    (c428737fbc8, 89fb4849ebd, ab5ae6d899c). The copy's absorbed uids, whose slot the marker holds, are a ``display``
    part of their own (``SHOWN_ABSORBED_SLOT``), written whenever the copy holds any, as the marker hides the
    owner's."""
    pair = ("FROM w.ent e JOIN old.messages m ON m.id = e.src JOIN old.messages o ON o.id = e.a_old"
            " WHERE e.ent_id BETWEEN ?1 AND ?2 AND e.edit_op = 'display'")
    copy_seq = "(SELECT s.seq FROM w.ent s WHERE s.old_id = e.src)"
    result_seq = _RESULT_SEQ.replace("e.seq", copy_seq)
    differs = ("(m.content IS NOT o.content OR m.tool_call_id IS NOT o.tool_call_id"
               " OR m.effect_disposition IS NOT o.effect_disposition)")
    out = [f"SELECT e.ent_id, 14, 'annotation', 'plain', 'display', NULL, NULL, NULL, NULL,"
           f" CAST((SELECT s.ent_id FROM w.ent s WHERE s.old_id = e.src) AS TEXT) {pair}",
           f"""SELECT e.ent_id, {CONTENT_SLOT}, CASE WHEN {_IS_RESULT} THEN 'tool_result' ELSE 'text' END,
                      {_CONTENT_FORMAT}, {content_audience},
                      CASE WHEN {_IS_RESULT} THEN m.tool_call_id END, CASE WHEN {_IS_RESULT} THEN {result_seq} END,
                      CASE WHEN {_IS_RESULT} THEN m.tool_name END,
                      CASE WHEN {_IS_RESULT} AND m.effect_disposition IN {_EFFECTS} THEN m.effect_disposition END,
                      {_CONTENT_BODY} {pair} AND {differs}"""]
    for ordinal, column, kind, fmt, audience in _TEXT_SLOTS:
        if ordinal == 14:
            continue
        out.append(f"SELECT e.ent_id, {ordinal}, '{kind}', '{fmt}', '{audience}', NULL, NULL, NULL, NULL,"
                   f" {_text(column)} {pair} AND m.{column} IS NOT NULL AND m.{column} IS NOT o.{column}")
        out.append(f"SELECT e.ent_id, {ordinal}, 'annotation', '{UNSET}', '{audience}', NULL, NULL, NULL, NULL,"
                   f" '' {pair} AND m.{column} IS NULL AND o.{column} IS NOT NULL")
    calls = "m.tool_calls IS NOT o.tool_calls"
    out.append(f"SELECT e.ent_id, {TOOL_CALL_BASE} + CAST(j.key AS INTEGER), 'tool_call', 'json', 'all',"
               f" CASE WHEN j.type = 'object' THEN COALESCE({call_id_sql('j.value')}, 'missing:' || j.key)"
               f" ELSE 'missing:' || j.key END, {copy_seq}, {_call_name()}, NULL, {_call_body()}"
               f" FROM w.ent e JOIN old.messages m ON m.id = e.src JOIN old.messages o ON o.id = e.a_old,"
               f" json_each(m.tool_calls) j WHERE e.ent_id BETWEEN ?1 AND ?2 AND e.edit_op = 'display' AND {calls}"
               f" AND {_CALLS_ARRAY}")
    out.append(f"SELECT e.ent_id, {RAW_TOOL_CALLS_SLOT}, 'provider_item', 'raw.tool_calls', 'all', NULL, NULL, NULL,"
               f" NULL, {_text('tool_calls')} {pair} AND {calls} AND m.tool_calls IS NOT NULL AND NOT {_CALLS_ARRAY}")
    out.append(f"SELECT e.ent_id, {RAW_TOOL_CALLS_SLOT}, 'annotation', '{UNSET}', 'all', NULL, NULL, NULL, NULL, ''"
               f" {pair} AND {calls} AND m.tool_calls IS NULL")
    # A slot main paints with a row of another uid (a back-slotted summary carrier, a forward-linked replay: 036
    # port-n3) or with a row of a summary carrier's uid (a carrier carried again as a plain row: port-n4) shows that
    # row's uid and time, its role and summary marker (main 89fb4849ebd, 00016e89fa0).
    out.append(f"SELECT e.ent_id, {SHOWN_UID_SLOT}, 'annotation', 'hermes.message_uid', 'display', NULL, NULL, NULL,"
               f" NULL, CAST(m.message_uid AS TEXT) {pair} AND (m.message_uid IS NOT o.message_uid"
               f" OR (o._compressed_summary AND NOT m._compressed_summary))")
    out.append(f"SELECT e.ent_id, {ROLE_SLOT}, 'annotation', 'hermes.role', 'display', NULL, NULL, NULL, NULL,"
               f" CAST(m.role AS TEXT) {pair} AND m.role IS NOT o.role")
    out.append(f"SELECT e.ent_id, {SUMMARY_SLOT}, 'annotation', 'hermes.compressed_summary', 'all', NULL, NULL, NULL,"
               f" NULL, '1' {pair} AND m._compressed_summary AND NOT o._compressed_summary")
    out.append(f"SELECT e.ent_id, {SUMMARY_SLOT}, 'annotation', '{UNSET}', 'all', NULL, NULL, NULL, NULL, ''"
               f" {pair} AND o._compressed_summary AND NOT m._compressed_summary")
    out.append(f"SELECT e.ent_id, {SHOWN_ARCHIVED_SLOT}, 'annotation', 'hermes.shown_archived', 'display', NULL, NULL,"
               f" NULL, NULL, '1' {pair} AND m.active = 0 AND m.compacted = 1")
    out.append(f"SELECT e.ent_id, {SHOWN_ABSORBED_SLOT}, 'annotation', 'hermes.absorbed_message_uids', 'display', NULL,"
               f" NULL, NULL, NULL, {_text('absorbed_message_uids')} {pair} AND m.absorbed_message_uids IS NOT NULL")
    mine, theirs = _tool_fields(), _tool_fields("o")
    out.append(f"SELECT e.ent_id, {TOOL_FIELDS_SLOT}, 'annotation', 'hermes.tool_fields', 'all', NULL, NULL, NULL,"
               f" NULL, {mine} {pair} AND ({mine}) IS NOT NULL AND ({mine}) IS NOT ({theirs})")
    out.append(f"SELECT e.ent_id, {TOOL_FIELDS_SLOT}, 'annotation', '{UNSET}', 'all', NULL, NULL, NULL, NULL, ''"
               f" {pair} AND ({mine}) IS NULL AND ({theirs}) IS NOT NULL")
    return out


_MESSAGES = """
INSERT INTO main.messages (id, session_id, seq, kind, role, created_at, finish_reason, token_count, from_seq, to_seq,
  prefix_sha256, prefix_cause, edit_op, legacy_uid)
SELECT e.ent_id, e.sess, e.seq,
       CASE WHEN e.old_id IS NULL THEN e.kind WHEN e.kind = 'compaction' THEN 'compaction'
            WHEN m.observed THEN 'observation' ELSE 'message' END,
       CASE WHEN e.old_id IS NOT NULL THEN CASE WHEN m.role IN ('system', 'user', 'assistant', 'tool') THEN m.role
                                                ELSE 'system' END END,
       CASE WHEN e.old_id IS NOT NULL THEN COALESCE(CAST(m.timestamp AS REAL), e.created_at, ?3)
            ELSE COALESCE(e.created_at, ?3) END,
       CASE WHEN e.old_id IS NOT NULL THEN CAST(m.finish_reason AS TEXT) END,
       CASE WHEN e.old_id IS NOT NULL AND typeof(m.token_count) = 'integer' THEN m.token_count END,
       e.from_seq, e.to_seq,
       CASE WHEN e.kind = 'prefix' THEN g.prefix_sha END,
       CASE WHEN e.kind = 'prefix' THEN 'import' END,
       CASE WHEN e.kind = 'edit' THEN e.edit_op END,
       CASE WHEN e.old_id IS NOT NULL THEN CAST(m.message_uid AS TEXT) END
FROM w.ent e JOIN w.seg g ON g.seg_id = e.seg LEFT JOIN old.messages m ON m.id = e.old_id
WHERE e.ent_id BETWEEN ?1 AND ?2 ORDER BY e.ent_id"""

_SPILL = f"""
INSERT OR IGNORE INTO pl.payloads (sha256, size, media_type, encoding, data, created_at)
SELECT v2_sha256(body), length(CAST(body AS BLOB)),
       CASE WHEN format = 'json' OR kind = 'tool_call' THEN 'application/json' ELSE 'text/plain' END, 'identity',
       CAST(body AS BLOB), ?1
FROM temp.chunk_parts WHERE length(CAST(body AS BLOB)) > {SPILL_BYTES} ORDER BY message_id, ordinal"""

_PARTS = f"""
INSERT INTO main.parts (message_id, ordinal, kind, format, audience, call_id, call_seq, tool_name, effect, body,
  blob_sha256)
SELECT message_id, ordinal, kind, format, audience, call_id, call_seq, tool_name, effect,
       CASE WHEN length(CAST(body AS BLOB)) > {SPILL_BYTES} THEN substr(body, 1, {PREVIEW_CHARS}) ELSE body END,
       CASE WHEN length(CAST(body AS BLOB)) > {SPILL_BYTES} THEN v2_sha256(body) END
FROM temp.chunk_parts ORDER BY message_id, ordinal"""


def entries_bounds(ctx: Ctx) -> tuple[int, int]:
    return 1, int(ctx.one("SELECT COALESCE(MAX(ent_id), 0) FROM w.ent"))


def entries_chunk(ctx: Ctx, lo: int, hi: int) -> dict[str, int]:
    """Write entries ``[lo, hi]`` and their parts (module docstring). An entry's cells are its ``src`` row's
    (``_fwd_plan``: a pruned row's versions come from its twins)."""
    c = ctx.conn
    c.execute(CHUNK_PARTS_DDL)
    c.execute("DELETE FROM temp.chunk_parts")
    entries = c.execute(_MESSAGES, (lo, hi, ctx.now)).rowcount
    c.execute(parts_select(), (lo, hi))
    spilled = c.execute(_SPILL, (ctx.now,)).rowcount
    parts = c.execute(_PARTS).rowcount
    c.execute("DELETE FROM temp.chunk_parts")
    return {"entries": entries, "parts": parts, "payload_parts": spilled}


def _mirrors(text: Any) -> list[tuple[str, Optional[str], float, bool]]:
    """``(author, emoji, at, seen)`` of the first well-formed reaction of each author a stored display metadata lists
    (the provider's append-time mirror rule)."""
    try:
        meta = json.loads(text)
    except (TypeError, ValueError):
        return []
    listed = meta.get("reactions") if isinstance(meta, dict) else None
    out, authors = [], set()
    for item in listed if isinstance(listed, list) else ():
        if not isinstance(item, dict) or not isinstance(item.get("author"), str) or item["author"] in authors:
            continue
        authors.add(item["author"])
        emoji = item.get("emoji")
        out.append((item["author"], str(emoji) if emoji else None, reaction_epoch(item.get("at")),
                    bool(item.get("seen"))))
    return out


def step_reactions(ctx: Ctx) -> dict[str, int]:
    """Each row's listed reactions mirrored into the ledger in list order, a ``seen`` one also taken (at the run
    clock, as the provider's append takes it at its write)."""
    rows = ctx.conn.execute(
        "SELECT e.ent_id, e.sess, m.display_metadata FROM w.ent e JOIN old.messages m ON m.id = e.old_id"
        " WHERE m.display_metadata LIKE '%\"reactions\"%' ORDER BY e.ent_id").fetchall()
    mirrored = takes = 0
    for ent_id, sess, text in rows:
        for author, emoji, at, seen in _mirrors(text):
            reaction_id = ctx.conn.execute(
                "INSERT INTO main.reactions (message_id, session_id, author, emoji, at) VALUES (?, ?, ?, ?, ?)",
                (ent_id, sess, author, emoji, at)).lastrowid
            mirrored += 1
            if seen:
                ctx.conn.execute("INSERT INTO main.reaction_takes (reaction_id, taken_at) VALUES (?, ?)",
                                 (reaction_id, ctx.now))
                takes += 1
    counts = {"reactions": mirrored, "reaction_takes": takes}
    for name, n in counts.items():
        ctx.count(name, n)
    return counts
