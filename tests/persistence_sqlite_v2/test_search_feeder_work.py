"""Search: one case per ledger line, each failing at the phase base
(``3f0a7265d0c3``) and passing after its commit, unless the line ends EXPLAINED (then the case pins the limit).

Lines: L28 S-N1, L29 S-a, L31 S-c, L32 S-d (explained), L39 S8 part (b), cause C7.
"""

from __future__ import annotations

import json
from typing import Any, Callable

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.search import SearchSort
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2.conversation import _parts
from persistence.sqlite_v2.projections import search_docs, search_query
from tests.contracts._scopes import profile_scope
from tests.contracts._sqlite_backend import _open_sqlite_backend
from tests.contracts._sqlite_v2_backend import _open_sqlite_v2_backend
from tests.persistence_sqlite_v2.test_search_v2 import append, ids, pj, session, store  # noqa: F401 (fixture)

T0 = 1_790_000_000.0
SCOPE = profile_scope("pp-j")
S = SessionId("pp-j")


def on_both(scenario: Callable[[Any], Any]) -> dict[str, Any]:
    """``scenario`` run on a fresh legacy store and a fresh sqlite-v2 store (the contract suites' backends: v2's
    search feeds before it answers, as legacy's index is written with the row)."""
    out = {}
    for name, opener in (("legacy", _open_sqlite_backend), ("v2", _open_sqlite_v2_backend)):
        with opener([SCOPE]) as backend:
            out[name] = scenario(backend.open(SCOPE))
    return out


def _new(role: str, content: Any, i: int, **fields: Any) -> NewMessage:
    return NewMessage(role, content, T0 + i, **fields)


# ------------------------------------------------------------------ L29 S-a: read_docs's Python work

def test_s_a_read_docs_builds_no_part_through_the_dataclass_init(store: Any, monkeypatch: pytest.MonkeyPatch):
    session(store, "s")
    row = append(store, "s", "assistant", "the answer", T0)
    inits: list[int] = []
    real = _parts.Part.__init__

    def counting(self: Any, *args: Any, **kwargs: Any) -> None:
        inits.append(1)
        real(self, *args, **kwargs)
    monkeypatch.setattr(_parts.Part, "__init__", counting)
    with store.holder().read(snapshot=True) as conn:
        doc = search_docs.read_docs(conn, [row])[row]
    assert doc.content == "the answer"
    assert inits == []                                         # base: one Part.__init__ per part row


def test_s_a_an_unedited_document_runs_no_overlay(store: Any, monkeypatch: pytest.MonkeyPatch):
    session(store, "s")
    plain = append(store, "s", "user", "never edited", T0)
    edited = append(store, "s", "user", "before the edit", T0 + 1)
    store.messages.set_user_message_content(SessionId("s"), edited, "after the edit")
    calls: list[int] = []
    real = search_docs.overlay

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(search_docs, "overlay", counting)
    with store.holder().read(snapshot=True) as conn:
        docs = search_docs.read_docs(conn, [plain, edited])
    assert (docs[plain].content, docs[edited].content) == ("never edited", "after the edit")
    assert len(calls) == 1                                     # base: one overlay per document, edited or not


def test_s_a_structured_content_is_decoded_once(store: Any, monkeypatch: pytest.MonkeyPatch):
    session(store, "s")
    value = [{"type": "text", "text": "caf\u00e9 menu"}, {"type": "image_url", "image_url": {"url": "x"}}]
    row = append(store, "s", "user", value, T0)
    loads: list[str] = []
    real = json.loads

    def counting(text: Any, *args: Any, **kwargs: Any) -> Any:
        loads.append(text)
        return real(text, *args, **kwargs)
    monkeypatch.setattr(json, "loads", counting)
    with store.holder().read(snapshot=True) as conn:
        doc = search_docs.read_docs(conn, [row])[row]
    monkeypatch.undo()
    assert doc.cells["content"] == value
    assert doc.content == search_docs.JSON_SENTINEL + json.dumps(value)    # legacy's column: ASCII-escaped JSON
    assert len(loads) == 1                                     # base: cells_from_parts and legacy_content each decode


def test_s_a_cells_and_column_match_the_full_cell_builder(store: Any):
    """Every cell search reads, and the legacy column, equal what ``cells_from_parts`` and the base's column give,
    over the content shapes a row stores (text, structured, invalid JSON, none, a tool result, tool fields, calls)."""
    session(store, "s")
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    rows = [
        append(store, "s", "user", "plain text", T0),
        append(store, "s", "user", {"k": "\u00fc"}, T0 + 1),
        append(store, "s", "assistant", None, T0 + 2, tool_calls=[call]),
        append(store, "s", "tool", "out", T0 + 3, tool_call_id="c1", tool_name="terminal"),
        append(store, "s", "tool", "loose", T0 + 4, tool_name="orphan"),
        append(store, "s", "user", "hidden row", T0 + 5, display_kind="hidden"),
        append(store, "s", "observer", "custom role", T0 + 6),
    ]
    with store.holder().read(snapshot=True) as conn:
        docs = search_docs.read_docs(conn, rows)
        parts: dict[int, list[Any]] = {}
        for r in conn.execute(search_docs._READ, {"ids": json.dumps(rows), "hits": "[]", "lo": 0, "hi": 0,
                                                  "facts": None}).fetchall():
            if r[0] == "p":
                parts.setdefault(r[1], []).append(_parts.part_of(r[14:24]))
    for row in rows:
        doc = docs[row]
        full = _parts.cells_from_parts({"kind": doc.kind, "role": doc.role, "created_at": doc.created_at,
                                        "token_count": None, "finish_reason": None, "legacy_uid": None},
                                       sorted(parts[row], key=lambda p: p.ordinal))
        for key in ("role", "content", "tool_name", "tool_calls", "display_kind"):
            assert doc.cells.get(key) == full[key], (row, key)
        part = next((p for p in parts[row] if p.ordinal == _parts.CONTENT_SLOT), None)
        if part is None or part.format == "null":
            expected = None
        elif part.format == "json":
            expected = search_docs.JSON_SENTINEL + json.dumps(json.loads(part.text or "null"))
        else:
            expected = part.text
        assert doc.content == expected, row


def test_s_a_context_rows_read_no_session_facts(store: Any):
    session(store, "s")
    hit, neighbour = append(store, "s", "user", "a hit", T0), append(store, "s", "assistant", "its neighbour", T0 + 1)
    with store.holder().read(snapshot=True) as conn:
        docs = search_docs.read_docs(conn, [hit, neighbour], facts=[hit])   # base: no facts parameter
    assert (docs[hit].source, docs[hit].session_started is not None) == ("cli", True)
    assert (docs[neighbour].source, docs[neighbour].session_started) == (None, None)
    assert docs[neighbour].cells["role"] == "assistant" and docs[neighbour].content == "its neighbour"
    store.search.feed_now()
    hits = store.search.search_messages("hit")
    assert [(h.source, [c.content for c in h.context]) for h in hits] == [("cli", ["a hit", "its neighbour"])]


# ------------------------------------------------------------------ L28 S-N1: the substring route's snippet

def _snippet_rows(store: Any, fields: Any = None) -> list[tuple[Any, ...]]:
    store.sessions.create(NewSession(session_id=S, source="cli"))
    repo = store.messages
    repo.append(S, _new("tool", "x" * 100 + " zeta here " + "y" * 100, 1, tool_call_id="c1", tool_name="alpha"))
    repo.append(S, _new("tool", "no term in this body", 2, tool_call_id="c2", tool_name="zetatool"))
    repo.append(S, _new("tool", "pre\x00 zeta post", 3, tool_call_id="c3", tool_name="beta"))
    repo.append(S, _new("tool", "", 4, tool_call_id="c4", tool_name="zetaempty"))
    repo.append(S, _new("tool", [{"type": "text", "text": "caf\u00e9"}], 5, tool_call_id="c5", tool_name="zetashot"))
    return [(h.snippet, h.tool_name) for h in store.search.search_messages(
        "zeta", role_filter=["tool"], sort=SearchSort.NEWEST, fields=fields)]


def test_s_n1_substring_snippets_are_legacy_s_cut_on_every_content_shape():
    """The tool leg's snippet is legacy's ``substr``/``instr`` cut: the term inside the text, the term only in the
    tool name (cut from the start), empty content, and structured content (legacy's NUL-led JSON column cuts to '';
    base: v2 cut its JSON spelling in Python and returned it). Legacy's LIKE matches nothing past a NUL."""
    both = on_both(_snippet_rows)
    assert [name for _s, name in both["legacy"]] == ["zetashot", "zetaempty", "zetatool", "alpha"]
    assert both["v2"] == both["legacy"]


def test_s_n1_a_snippet_page_of_the_substring_route_reads_no_documents(monkeypatch: pytest.MonkeyPatch):
    """The statement cuts the snippet with the page, so a page asking for ids and snippets reads no document (base:
    every hit's document was read and decoded to cut its snippet in Python)."""
    legacy = on_both(lambda s: _snippet_rows(s, ["id", "snippet"]))["legacy"]

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the snippet page read documents")
    monkeypatch.setattr(search_query, "read_docs", refuse)
    with _open_sqlite_v2_backend([SCOPE]) as backend:
        v2 = _snippet_rows(backend.open(SCOPE), ["id", "snippet"])
    assert [s for s, _n in v2] == [s for s, _n in legacy] and len(v2) == 4


# ------------------------------------------------------------------ L39 S8 (b): the F_TOOL bit has a reader

def _set_flags(store: Any, docid: int, flags: int) -> None:
    store.holder().write(lambda c: c.execute("UPDATE search_doc SET flags = ? WHERE docid = ?", (flags, docid)),
                         file="projections")


@pytest.mark.parametrize("route", ["words", "substring"])
def test_a_role_filter_reads_the_tool_bit_before_the_entry(store: Any, route: str):
    """The bit is written for every tool row and read by every role filter: a document whose bit says no filtered
    role can match is dropped on ``search_doc`` alone (pinned here by a projection whose bit disagrees with its entry;
    base: the bit had no reader, so both rows were still returned)."""
    session(store, "s")
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    append(store, "s", "assistant", None, T0, tool_calls=[call])
    tool = append(store, "s", "tool", "bitword output", T0 + 1, tool_call_id="c1", tool_name="terminal")
    user = append(store, "s", "user", "bitword question", T0 + 2)
    store.search.feed_now()
    flags = dict(pj(store, "SELECT docid, flags FROM search_doc"))
    assert flags[tool] & search_docs.F_TOOL and not flags[user] & search_docs.F_TOOL
    roles = ["tool"] if route == "substring" else ["tool", "user"]
    assert sorted(ids(store, "bitword", role_filter=roles)) == ([tool] if route == "substring" else [tool, user])
    _set_flags(store, tool, flags[tool] & ~search_docs.F_TOOL)
    _set_flags(store, user, flags[user] | search_docs.F_TOOL)
    expected = [] if route == "substring" else [tool, user]    # the swapped bits still allow both on ["tool","user"]
    assert sorted(ids(store, "bitword", role_filter=roles)) == expected
    assert ids(store, "bitword", role_filter=["user"]) == []    # base: [user]


# ------------------------------------------------------------------ L31 S-c: the cover probes seek by kind

# The base's cover probe (``search_query._COVER`` at 3f0a7265d0c3), the reference of the parity check.
_BASE_COVER = """EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq
    WHERE c.session_id = {sid} AND c.kind != 'message' AND c.seq > {seq} AND {which}
      AND {seq} BETWEEN c.from_seq AND c.to_seq)"""
_BASE_REWOUND = _BASE_COVER.format(sid="m.session_id", seq="m.seq",
                                   which="(c.kind = 'rewind' OR c.edit_op = 'deactivate')")
_BASE_ARCHIVED = _BASE_COVER.format(sid="m.session_id", seq="m.seq", which="c.kind IN ('compaction', 'prune')")


def test_s_c_the_cover_probes_seek_messages_edits_by_kind(store: Any):
    with store.holder().read() as conn:
        for probe in (search_query._rewound("m.session_id", "m.seq"), search_query._archived("m.session_id", "m.seq")):
            plan = " | ".join(r[3] for r in conn.execute(
                f"EXPLAIN QUERY PLAN SELECT m.id FROM messages m WHERE m.session_id = 's' AND {probe}"))
            assert "messages_edits (session_id=? AND kind=? AND seq>?)" in plan, plan   # base: messages_edits_seq
            assert "messages_edits_seq" not in plan, plan


def test_s_c_parity_with_the_base_probe_over_every_cover_kind(store: Any):
    """Every entry of a log holding each cover kind (rewind, deactivate, compaction, prune), nested and overlapping,
    plus the edits and prefix entries the old walk also read: the new probes answer exactly as the base's."""
    import random
    rng = random.Random(36)
    session(store, "s")
    rows: list[tuple] = []
    seq = 0
    for _ in range(400):
        seq += 1
        pick = rng.random()
        if seq < 5 or pick < 0.55:
            rows.append(("message", "user", None, None, None))
        elif pick < 0.65:
            lo = rng.randint(1, seq - 1)
            rows.append(("rewind", None, lo, rng.randint(lo, seq - 1), None))
        elif pick < 0.72:
            lo = rng.randint(1, seq - 1)
            rows.append(("compaction", "assistant", lo, rng.randint(lo, seq - 1), None))
        elif pick < 0.79:
            lo = rng.randint(1, seq - 1)
            rows.append(("prune", None, lo, rng.randint(lo, seq - 1), None))
        else:
            target = rng.randint(1, seq - 1)
            op = rng.choice(["deactivate", "content", "prune_rewrite", "display"])
            rows.append(("edit", None, target, target, op))

    def write(conn: Any) -> None:
        conn.execute("DELETE FROM messages WHERE session_id = 's'")
        conn.executemany(
            "INSERT INTO messages(session_id, seq, kind, role, created_at, from_seq, to_seq, edit_op) "
            "VALUES ('s', ?, ?, ?, ?, ?, ?, ?)",
            [(i + 1, kind, role, T0 + i, lo, hi, op) for i, (kind, role, lo, hi, op) in enumerate(rows)])
    store.holder().write(write)
    new_rewound = search_query._rewound("m.session_id", "m.seq")
    new_archived = search_query._archived("m.session_id", "m.seq")
    with store.holder().read() as conn:
        got = conn.execute(f"""SELECT m.seq, {_BASE_REWOUND}, {new_rewound}, {_BASE_ARCHIVED}, {new_archived}
                               FROM messages m WHERE m.session_id = 's'""").fetchall()
    assert len(got) == 400
    assert sum(r[1] for r in got) > 20 and sum(r[3] for r in got) > 20          # both covers occur
    assert [(r[0], r[1], r[3]) for r in got] == [(r[0], r[2], r[4]) for r in got]


# ------------------------------------------------------------------ C7: a pruned tool output's original is searchable

_CALL = {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
_ORIGINAL = "zebracorn long output of the terminal"


def _pruned_tool_turn(store: Any) -> None:
    """A tool result whose body a prune rewrote in place (``rewrite_pruned_rows``): legacy keeps the original as an
    archived twin row, v2 as the entry's own part under a ``prune_rewrite`` edit (cause C7's data shape)."""
    from persistence.conversation.messages import HeldMessage, PrunedRowChange
    store.sessions.create(NewSession(session_id=S, source="cli"))
    repo = store.messages
    repo.append(S, _new("user", "run it", 0))
    repo.append(S, _new("assistant", "", 1, tool_calls=(_CALL,)))
    result = repo.append(S, _new("tool", _ORIGINAL, 2, tool_call_id="call-1", tool_name="terminal"))
    held = HeldMessage(role="tool", content=_ORIGINAL, tool_call_id="call-1", row_id=result, persisted=True)
    stub = _new("tool", "[pruned]", 2, tool_call_id="call-1", tool_name="terminal")
    written = _new("tool", _ORIGINAL, 2, tool_call_id="call-1", tool_name="terminal")
    assert repo.rewrite_pruned_rows(S, [PrunedRowChange(held, stub, written)]).rewritten == 1


def _answers(store: Any) -> dict[str, Any]:
    """Every search of the shape, each hit as legacy and v2 must agree on it, plus whether each hit is the archived
    row an ALL read shows with the pre-prune body (the hit ids differ by backend: legacy's twin row, v2's edit)."""
    from persistence import RowVisibility
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    _pruned_tool_turn(store)
    archived = {int(r.id): r.content for r in store.messages.read_transcript(S, TranscriptRead(view=TranscriptView.ALL))
                if r.visibility is RowVisibility.COMPACTION_ARCHIVED}
    out: dict[str, Any] = {}
    for name, query, kwargs in (("tool leg", "zebracorn", {"role_filter": ["tool"]}),
                                ("tool leg substring", "corn long", {"role_filter": ["tool"]}),
                                ("word route", "zebracorn", {}),
                                ("compacted in session", "zebracorn", {"compacted_in_session": S}),
                                ("live stub", "pruned", {"role_filter": ["tool"]})):
        hits = store.search.search_messages(query, **kwargs)
        out[name] = [(h.role, h.snippet, h.tool_name, h.timestamp, h.source, archived.get(int(h.message_id)),
                      [(c.role, c.content) for c in h.context]) for h in hits]
    return out


def test_a_pruned_tool_output_s_original_answers_as_legacy_s_twin():
    """Legacy's answer on the cause's shape: the compacted-in-session filter returns the archived twin (the pre-prune
    body, its snippet, tool name and time, the stub before it as context); the live stub still answers its own text.
    A display search (the tool leg, the word route) no longer returns the twin while its uid has a live row: main
    89fb4849ebd made a superseded archive no search target of its own (at the base,
    ``persistence/sqlite/conversation/_store/uid_projection.py:291``, ``search_representative_sql``), port-search's
    R2. Base: v2 returned nothing for the original's text."""
    both = on_both(_answers)
    legacy = both["legacy"]
    for name in ("tool leg", "tool leg substring", "word route"):
        assert legacy[name] == [], (name, legacy[name])
    assert len(legacy["compacted in session"]) == 1 and legacy["compacted in session"][0][5] == _ORIGINAL
    assert len(legacy["live stub"]) == 1 and legacy["live stub"][0][5] is None
    v2 = both["v2"]
    # Outside C7, reported for Jonny: legacy's context window around a live row includes its twin row (any row by
    # (timestamp, id)); v2's context rows are presenting entries only. Every other field, and every twin hit's
    # context, is legacy's.
    assert legacy["live stub"][0][6][-1] == ("tool", _ORIGINAL) and v2["live stub"][0][6] == legacy["live stub"][0][6][:-1]
    v2["live stub"] = [h[:6] for h in v2["live stub"]]
    legacy["live stub"] = [h[:6] for h in legacy["live stub"]]
    assert v2 == legacy


def test_the_feeder_writes_the_twin_and_rebuild_and_purge_keep_the_index_exact(store: Any):
    """v2's side of C7: the twin document is the edit's id over the entry it rewrote; a rebuild of the projection
    writes it again (what an existing store needs to index the twins of prunes fed before this change), and a
    cleared transcript purges it with the averages exact. The twin answers the compacted-in-session filter; a display
    search does not return it while its uid has a live row (main 89fb4849ebd, port-search's R2)."""
    from tests.persistence_sqlite_v2.test_search_v2 import assert_averages_exact
    archived = {"role_filter": ["tool"], "compacted_in_session": S}
    _pruned_tool_turn(store)
    store.search.feed_now()
    with store.holder().read() as conn:
        (edit, owner), = conn.execute("SELECT id, (SELECT t.id FROM messages t WHERE t.session_id = e.session_id "
                                      "AND t.seq = e.to_seq) FROM messages e WHERE e.edit_op = 'prune_rewrite'")
    docs = {r[0]: r[1:] for r in pj(store, "SELECT docid, message_id, flags FROM search_doc")}
    assert docs[edit] == (owner, search_docs.F_TOOL | search_docs.F_TWIN)            # base: no twin document
    assert docs[owner] == (owner, search_docs.F_TOOL)
    assert ids(store, "zebracorn", **archived) == [edit]
    assert ids(store, "zebracorn", role_filter=["tool"]) == [] and ids(store, "zebracorn") == []
    assert ids(store, "pruned") == [owner]
    assert_averages_exact(store)
    store.holder().write(lambda c: c.execute("DELETE FROM search_doc WHERE docid = ?", (edit,)), file="projections")
    assert ids(store, "zebracorn", **archived) == []                               # a projection fed before the fix
    assert store.search.rebuild_search_index() == 2
    assert ids(store, "zebracorn", **archived) == [edit]
    assert_averages_exact(store)
    from persistence.sqlite_v2.projections import search_purge
    store.messages.clear_transcript(S)
    store.search.feed_now()
    search_purge.drain_purge(store.holder())
    assert pj(store, "SELECT docid FROM search_doc") == []      # the twin's docid (the edit's id) was queued too
    assert ids(store, "zebracorn", **archived) == [] and ids(store, "zebracorn") == []
    assert_averages_exact(store)


# ------------------------------------------------------------------ L32 S-d: EXPLAINED, no parity

def test_s_d_seq_order_is_not_legacy_s_context_order():
    """S-d would read each hit's neighbours in seq order (the autoindex) instead of (timestamp, id). There is no
    parity: a write may carry a timestamp earlier than rows stored before it (``_parts.epochs`` keeps any valid given
    epoch; a migrated store keeps legacy's), and legacy's context is by (timestamp, id). On such a log the seq-order
    neighbours are another context; v2 today answers legacy's. The index that would serve (timestamp, id) order,
    ``messages(session_id, created_at, id)``, is DDL ruled out (S1, P2 row E10)."""
    def context(store: Any) -> list[tuple[str, str]]:
        store.sessions.create(NewSession(session_id=S, source="cli"))
        store.messages.append(S, _new("user", "alphaword asked", 10))
        store.messages.append(S, _new("assistant", "an earlier-stamped answer", 0))
        store.messages.append(S, _new("user", "a later turn", 20))
        (hit,) = store.search.search_messages("alphaword")
        return [(c.role, c.content) for c in hit.context]
    both = on_both(context)
    by_time = [("assistant", "an earlier-stamped answer"), ("user", "alphaword asked"), ("user", "a later turn")]
    by_seq = [("user", "alphaword asked"), ("assistant", "an earlier-stamped answer")]
    assert both["legacy"] == by_time and both["v2"] == by_time and by_seq != by_time


# ------------------------------------------------------------------ review R1 (F1, F2, F5, F6, F7)

def test_a_twin_read_before_a_session_delete_is_never_written(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                                       tmp_path: Any):
    """The feeder reads a pruned turn, the session is deleted before its write commits: the delete queued the entry,
    not the in-flight twin, so the twin is written only while its entry still is (R1 F1's reproduction)."""
    from persistence.sqlite_v2.projections import search_purge
    _pruned_tool_turn(store)
    holder = store.holder()
    original = holder.write

    def intercept(fn: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("file") == "projections":
            monkeypatch.setattr(holder, "write", original)
            assert store.sessions.delete(S, media_root=str(tmp_path)) == (str(S),)
        return original(fn, *args, **kwargs)
    monkeypatch.setattr(holder, "write", intercept)
    store.search.feed_now()
    search_purge.drain_purge(holder)
    assert pj(store, "SELECT docid, message_id, flags FROM search_doc") == []


def _pruned_twice(store: Any) -> dict[str, Any]:
    from persistence.conversation.messages import HeldMessage, PrunedRowChange
    store.sessions.create(NewSession(session_id=S, source="cli"))
    repo = store.messages

    def tool(body: str, name: str) -> NewMessage:
        return _new("tool", body, 2, tool_call_id="c", tool_name=name)
    row = repo.append(S, tool("bodyone", "nameone"))
    for old, new, name, nxt in (("bodyone", "bodytwo", "nameone", "nametwo"),
                                ("bodytwo", "bodythree", "nametwo", "namethree")):
        held = HeldMessage(role="tool", content=old, tool_call_id="c", row_id=row, persisted=True)
        assert repo.rewrite_pruned_rows(S, [PrunedRowChange(held, tool(new, nxt), tool(old, name))]).rewritten == 1
    out = {}
    for key, query, kwargs in (("oldname", "nameone", {"role_filter": ["tool"], "compacted_in_session": S}),
                               ("oldname display", "nameone", {"role_filter": ["tool"]}),
                               ("midname", "nametwo", {"role_filter": ["tool"], "compacted_in_session": S}),
                               ("newname", "namethree", {"role_filter": ["tool"]}),
                               ("bodies", "body", {"role_filter": ["tool"]})):
        out[key] = sorted((h.tool_name, h.snippet) for h in store.search.search_messages(query, **kwargs))
    return out


def test_each_twin_matches_its_own_version_s_tool_name():
    """A row pruned twice, each prune renaming its tool: each version (two twins and the live row) answers under its
    own tool name, as legacy's rows do (R1 F2: v2 matched every version on the original's name). A twin answers the
    compacted-in-session filter; a display search does not return it while its uid has a live row (main
    89fb4849ebd, port-search's R2)."""
    both = on_both(_pruned_twice)
    assert both["legacy"]["oldname"] == [("nameone", "bodyone")]
    assert both["legacy"]["oldname display"] == []
    assert both["v2"] == both["legacy"]


def test_s_n1_r1f7_an_id_page_cuts_no_snippet(store: Any):
    _pruned_tool_turn(store)
    store.search.feed_now()
    calls: list[tuple[str, str]] = []
    with store.holder().read(snapshot=True) as conn:
        conn._conn.create_function("instr", 2, lambda a, b: calls.append((a, b)) or a.find(b) + 1)
        got = search_query.search(conn, "pruned", order="newest", filters=search_query.Filters(role_filter=["tool"]),
                                  fields=("id",))
        assert [h.id for h in got] and calls == []
        search_query.search(conn, "pruned", order="newest", filters=search_query.Filters(role_filter=["tool"]),
                            fields=("id", "snippet"))
        assert calls


def test_s_a_r1f5_context_rows_seek_no_session_table():
    """The session facts are CASE-guarded scalar reads, so a document ``:facts`` does not name never seeks
    ``sessions``, ``session_origins`` or ``links`` (R1 F5: a LEFT JOIN with the guard in its ON clause still sought)."""
    sql = search_docs._READ
    assert not any(f"JOIN {t} " in sql for t in ("sessions", "session_origins", "links"))
    assert sql.count(f"CASE WHEN {search_docs._FACTS} THEN (SELECT") == 4


def test_the_tool_bit_is_its_own_conjunct():
    """The tool-bit test reads only ``d`` and stands as its own conjunct, so the planner evaluates it in the
    document's loop, before the entry is sought (R1 F6: inside one term with the entry's role it ran after)."""
    where = search_query._filters("d.session_id", "d.seq")
    first = where.split("\n", 1)[0].strip()
    assert first == "(:roles IS NULL OR CASE WHEN (d.flags & 2) != 0 THEN :rtool ELSE :rother END)"
