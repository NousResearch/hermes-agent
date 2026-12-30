"""Tests for the single-shape session_search tool.

Four calling shapes:
  1. DISCOVERY — pass query → FTS5 + adaptive/full hydration
  2. SCROLL    — pass session_id + around_message_id → just the window
  3. READ      — pass session_id → whole or head/tail-truncated session
  4. BROWSE    — no args → recent sessions chronologically

All run zero LLM calls.
"""
import json
import time
from datetime import datetime, timezone, UTC
from types import SimpleNamespace

import pytest

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tools.session_search_tool import (
    _format_timestamp,
    _is_compacted_message,
    _resolve_to_parent,
    _session_link,
    _shape_message,
    session_search,
)


@pytest.fixture
def db(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        yield handle


@pytest.fixture
def persistence(tmp_path):
    """A read-only storage interface handle on the ``db`` fixture's store."""
    from persistence_assembly import open_persistence_reader

    with open_persistence_reader(tmp_path) as handle:
        yield handle


@pytest.mark.parametrize("query", ["When is the freezer audit or inspection?", "When did Dr. Okafor inspect the freezer?"])
def test_natural_question_retries_a_miss_without_relaxing_explicit_syntax(db, persistence, query):
    seed_session(db, "archive", "cli")
    seed_messages(db, "archive", {"role": "user", "content": "Dr. Okafor moved the freezer audit to Tuesday."})
    result = json.loads(session_search(query=query, persistence=persistence))
    assert [r["session_id"] for r in result["results"]] == ["archive"]
    assert result["relaxed_from"] == query
    for exact in ('"freezer inspection"?', 'freezer NOT audit?', 'missing OR absent?', 'freezer or inspection'):
        assert not json.loads(session_search(query=exact, persistence=persistence))["results"]


@pytest.mark.parametrize("roles", ["tool", "user,tool"])
def test_natural_question_keeps_tool_exclusions(db, persistence, roles):
    seed_session(db, "failedonly", "cli")
    seed_messages(db, "failedonly", {"role": "tool", "content": "failed"})
    result = json.loads(session_search(query="deployed not failed?", role_filter=roles, persistence=persistence))
    assert result["success"] and not result["results"]


def test_natural_question_retries_after_live_echo(db, persistence):
    query = "When is the freezer audit or inspection?"
    seed_session(db, "live", "cli")
    seed_messages(db, "live", {"role": "user", "content": query})
    seed_session(db, "archive", "cli")
    seed_messages(db, "archive", {"role": "user", "content": "Freezer audit is on Tuesday."})
    result = json.loads(session_search(query=query, current_session_id="live", persistence=persistence))
    assert [r["session_id"] for r in result["results"]] == ["archive"]
    assert result["relaxed_from"] == query


def test_natural_question_keeps_stale_index_exclusion(db, persistence, monkeypatch):
    seed_session(db, "archive", "cli")
    seed_messages(db, "archive", {"role": "user", "content": "failed"})
    monkeypatch.setattr(raw_holder(persistence), "_fts_stale", True)
    result = json.loads(session_search(query="deployed not failed?", persistence=persistence))
    assert result["success"] and not result["results"]


@pytest.mark.parametrize("mode", ["query", "scroll", "bookend", "title", "undone_anchor"])
def test_rewound_turn_not_in_recall(db, persistence, mode):
    sid = "colors"
    seed_session(db, sid, "cli", title="Palette notebook")
    seed_messages(db, sid, {"role": "user", "content": "Packing checklist"},
                  {"role": "assistant", "content": "Ready"},
                  {"role": "user", "content": "Choose marigold"},
                  {"role": "assistant", "content": "Old confirmation"})
    undone = db.messages.read_transcript(sid)[2].id
    db.messages.rewind_user_turn(sid, 1)
    if mode == "bookend":
        seed_messages(db, sid, *({"role": "assistant", "content": f"detail {i}"} for i in range(9)))
    seed_messages(db, sid, {"role": "user", "content": "Choose cyan for lighthouse"})
    anchor = db.messages.read_transcript(sid)[-1].id
    args = {"query": "Palette notebook" if mode == "title" else "lighthouse"}
    if mode in ("scroll", "undone_anchor"):
        args = {"session_id": sid, "around_message_id": undone if mode == "undone_anchor" else anchor}
    raw = session_search(persistence=persistence, current_session_id="other", **args)
    assert "Choose marigold" not in raw and "Old confirmation" not in raw
    assert "Choose cyan" in raw and json.loads(raw)["success"]
    if mode == "undone_anchor":  # named through the compression parent, the id still scrolls its own session
        seed_session(db, "before", "cli")
        raw_holder(db)._execute_write(lambda conn: conn.execute("UPDATE sessions SET parent_session_id = 'before' WHERE id = ?", (sid,)))
        by_parent = json.loads(session_search(persistence=persistence, session_id="before", around_message_id=undone))
        assert (by_parent["session_id"], by_parent["around_message_id"]) == (sid, anchor)


def test_recall_keeps_original_ids_across_carried_tail(db, persistence):
    from agent.compaction.context_compressor import _rewritten
    from persistence.conversation.messages import ConversationRequest

    sid = "carry"
    seed_session(db, sid, "cli", title="Deployment notebook")
    seed_session(db, "foreign", "cli")
    first = seed_messages(db, sid, {"role": "user", "content": "launch checklist"})[0]
    gap = seed_messages(db, "foreign", {"role": "user", "content": "other"})[0]
    original, unchanged = seed_messages(db, sid, {"role": "tool", "tool_name": "terminal", "content": "original log"},
                                        {"role": "assistant", "content": "original reply"})
    live = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(include_row_ids=True))]
    db.messages.compact(sid, [NewMessage.from_live(m) for m in [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"}, _rewritten(live[1], "stub"), live[2]]],
        carried_tail_count=2)
    for requested, expected in ((unchanged, unchanged), (gap, original), (first, first)):
        out = json.loads(session_search(session_id=sid, around_message_id=requested, window=2, persistence=persistence))
        assert out["around_message_id"] == expected
        assert [m["id"] for m in out["messages"]][:3] == [first, original, unchanged]
    view = persistence.messages.read_anchored_view(sid, first, window=0, bookend=5, keep_roles=None, exclude_rewound=True)
    assert [m.id for m in view.bookend_end][:2] == [original, unchanged]


def _seed_modpack_sessions(db):
    """Create three sessions about a modpack so FTS5 has hits to dedupe."""
    now = int(time.time())
    # Older session — modpack origin
    seed_session(db, "s_oldest", "cli")
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = ?, title = ? WHERE id = ?",
        (now - 30000, "Building the Modpack", "s_oldest"),
    ))
    seed_messages(db, "s_oldest", {"role": "user", "content": "Let's build a Minecraft modpack"})
    seed_messages(db, "s_oldest", {"role": "assistant", "content": "Great. Let me scaffold the modpack repo."})
    seed_messages(db, "s_oldest", {"role": "user", "content": "Use NeoForge 1.21.1"})
    seed_messages(db, "s_oldest", {"role": "assistant", "content": "Done. Modpack repo created with NeoForge 1.21.1."})
    seed_messages(db, "s_oldest", {"role": "assistant", "content": "Tier-0 mods installed; modpack smoke test passes."})

    # Middle session — modpack quest coverage
    seed_session(db, "s_middle", "cli")
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = ?, title = ? WHERE id = ?",
        (now - 15000, "Modpack Quest Coverage", "s_middle"),
    ))
    seed_messages(db, "s_middle", {"role": "user", "content": "Deep-dive every modpack reference quest guide"})
    seed_messages(db, "s_middle", {
        "role": "assistant",
        "content": "Surveying ATM10 questbook for modpack inspiration.",
    })
    seed_messages(db, "s_middle", {"role": "user", "content": "Update the modpack version too"})
    seed_messages(db, "s_middle", {
        "role": "assistant",
        "content": "Modpack version bumped 0.4 → 0.8.5; quest coverage page added.",
    })

    # Newest session — modpack mob spawn fix
    seed_session(db, "s_newest", "cli")
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET started_at = ?, title = ? WHERE id = ?",
        (now - 1000, "Modpack Mob Spawn Fix", "s_newest"),
    ))
    seed_messages(db, "s_newest", {"role": "user", "content": "Fix the modpack mob spawning"})
    seed_messages(db, "s_newest", {
        "role": "assistant",
        "content": "Investigating elite mob gating in the modpack KubeJS.",
    })
    seed_messages(db, "s_newest", {
        "role": "assistant",
        "content": "Shipped commit b850442. Modpack alternator nerfed too.",
    })


# =========================================================================
# Schema invariants
# =========================================================================


class TestFormatTimestamp:
    def test_formats_unix_and_passes_through_the_rest(self):
        assert "2023" in _format_timestamp(1700000000)
        assert _format_timestamp(None) == "unknown"
        assert _format_timestamp("not-a-number-string") == "not-a-number-string"


# =========================================================================
# Browse shape (no args)
# =========================================================================

class TestBrowseShape:
    def test_browse_uses_bounded_recent_path(self):
        class _Sessions:
            rich_called = False
            bounded_query = None

            def list_recent_sessions(self, query):
                self.bounded_query = query
                return ()

            def list_sessions(self, *_args, **_kwargs):
                self.rich_called = True
                raise AssertionError("unbounded rich listing must not be used")

        sessions = _Sessions()
        result = json.loads(session_search(persistence=SimpleNamespace(sessions=sessions)))

        assert result["success"] is True
        assert sessions.rich_called is False
        assert sessions.bounded_query is not None

    def test_browse_fails_closed_without_bounded_database_capability(self):
        class _LegacySessions:
            def list_sessions(self, *_args, **_kwargs):
                raise AssertionError("known-unbounded fallback must not be called")

        result = json.loads(session_search(persistence=SimpleNamespace(sessions=_LegacySessions())))

        assert result["success"] is False

    def test_lazy_database_is_released_after_search(self, monkeypatch):
        from contextlib import contextmanager

        class _Reader:
            released = 0
            sessions = SimpleNamespace(list_recent_sessions=lambda _query: ())

            def ready(self):
                pass

        reader = _Reader()

        @contextmanager
        def _open_reader(_target):
            try:
                yield reader
            finally:
                reader.released += 1

        monkeypatch.setattr("persistence_assembly.open_persistence_reader", _open_reader)

        result = json.loads(session_search())

        assert result["success"] is True
        assert reader.released == 1

    def test_cross_profile_database_is_closed_but_shared_database_is_not(
        self, monkeypatch
    ):
        class _Handle:
            def __init__(self):
                self.closed = 0
                self.sessions = SimpleNamespace(list_recent_sessions=lambda _query: ())

            def close(self):
                self.closed += 1

        shared = _Handle()
        profile_handle = _Handle()

        def _resolve(_profile, handles):
            handles.callback(profile_handle.close)
            return profile_handle

        monkeypatch.setattr("tools.session_search_tool._resolve_profile_db", _resolve)

        result = json.loads(session_search(persistence=shared, profile="work"))

        assert result["success"] is True
        assert profile_handle.closed == 1
        assert shared.closed == 0

    def test_no_args_returns_recent_sessions(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(db=db, persistence=persistence))
        assert result["success"] is True
        assert result["mode"] == "browse"
        assert result["count"] >= 3

    def test_browse_excludes_current_session(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(db=db, persistence=persistence, current_session_id="s_newest"))
        sids = [r["session_id"] for r in result["results"]]
        assert "s_newest" not in sids

    def test_derived_metadata_is_strictly_redacted_but_explicit_messages_are_not(self, db):
        secret = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"  # split: push protection
        seed_session(db, "s_secret", "cli", title=f"Deploy credentials {secret}")
        seed_messages(db, "s_secret", {"role": "user", "content": f"deployneedle uses {secret}"})

        discovered = json.loads(session_search(query="deployneedle", db=db, persistence=db))["results"][0]
        browsed = next(
            row for row in json.loads(session_search(db=db, persistence=db))["results"]
            if row["session_id"] == "s_secret"
        )
        read = json.loads(session_search(session_id="s_secret", db=db, persistence=db))

        assert secret not in discovered["title"]
        assert secret not in discovered["snippet"]
        assert secret not in browsed["title"]
        assert secret not in browsed["preview"]
        assert secret not in read["session_meta"]["title"]
        assert secret in read["messages"][0]["content"]


# =========================================================================
# Discovery shape (with query)
# =========================================================================

class TestDiscoveryShape:

    def test_full_detail_returns_bookends_and_window_for_every_hit(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(
            query="modpack", limit=3, detail="full", db=db, persistence=persistence
        ))
        assert result["success"] is True
        assert result["mode"] == "discover"
        assert result["detail"] == "full"
        assert result["count"] >= 1
        for hit in result["results"]:
            assert hit["detail"] == "full"
            assert "bookend_start" in hit
            assert "messages" in hit
            assert "bookend_end" in hit
            assert "match_message_id" in hit
            assert "snippet" in hit
            assert "messages_before" in hit
            assert "messages_after" in hit

    def test_default_discovery_keeps_top_full_and_compacts_lower_hits(self, db, persistence):
        _seed_modpack_sessions(db)

        result = json.loads(session_search(query="modpack", limit=3, db=db, persistence=persistence))

        assert result["success"] is True
        assert result["detail"] == "adaptive"
        assert len(result["results"]) == 3

        top, *lower = result["results"]
        assert top["detail"] == "full"
        assert "bookend_start" in top
        assert len(top["messages"]) > 1
        assert "bookend_end" in top

        for hit in lower:
            assert hit["detail"] == "compact"
            assert hit["bookend_start"] == []
            assert len(hit["messages"]) == 1
            assert hit["messages"][0]["id"] == hit["match_message_id"]
            assert hit["messages"][0]["anchor"] is True
            assert hit["bookend_end"] == []

    def test_adaptive_detail_preserves_ranking_and_reduces_payload(self, db, persistence):
        now = int(time.time())
        for session_index in range(3):
            session_id = f"payload_{session_index}"
            seed_session(db, session_id, "cli")
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET started_at = ? WHERE id = ?",
                (now - session_index, session_id),
            ))
            for message_index in range(8):
                seed_messages(db, session_id, {
                    "role": "user" if message_index % 2 == 0 else "assistant",
                    "content": f"opening {session_index}-{message_index} " + "o" * 2500,
                })
            seed_messages(db, session_id, {
                "role": "user",
                "content": f"payloadneedle anchor {session_index} " + "a" * 3500,
            })
            for message_index in range(8):
                seed_messages(db, session_id, {
                    "role": "assistant" if message_index % 2 == 0 else "user",
                    "content": f"closing {session_index}-{message_index} " + "c" * 2500,
                })

        adaptive_json = session_search(query="payloadneedle", limit=3, db=db, persistence=persistence)
        full_json = session_search(
            query="payloadneedle", limit=3, detail="full", db=db, persistence=persistence
        )
        adaptive = json.loads(adaptive_json)
        full = json.loads(full_json)

        assert [r["session_id"] for r in adaptive["results"]] == [
            r["session_id"] for r in full["results"]
        ]
        assert [r["match_message_id"] for r in adaptive["results"]] == [
            r["match_message_id"] for r in full["results"]
        ]
        assert len(adaptive_json.encode("utf-8")) < len(full_json.encode("utf-8")) * 0.6


    def test_current_session_filtered_out(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="modpack", db=db, persistence=persistence, current_session_id="s_newest"))
        sids = [r["session_id"] for r in result["results"]]
        assert "s_newest" not in sids

    def test_compacted_tool_output_requires_tool_role_and_full_detail(self, db, persistence):
        """Recovery discovery must be able to return an archived tool row.

        The normal discovery default intentionally excludes tool output, so a
        compaction-era recovery pointer must opt into the tool role. The
        current-session guard still permits the archived row because it has
        left live context.
        """
        session_id = "s_compacted_tool"
        marker = "EXACT_TOOL_RECOVERY_MARKER /tmp/output.txt"
        seed_session(db, session_id, "cli")
        seed_messages(db, session_id, {"role": "user", "content": "Run the command"})
        tool_id = seed_messages(db, session_id, {"role": "tool", "content": marker, "tool_name": "terminal"})[0]
        db.messages.compact(session_id, [NewMessage.from_live(m) for m in [
            {"role": "user", "content": "[CONTEXT COMPACTION] command summary"},
            {"role": "assistant", "content": "The command was compacted."},
        ]])
        assert _is_compacted_message(persistence, tool_id) is True

        default = json.loads(session_search(
            query="EXACT_TOOL_RECOVERY_MARKER", persistence=persistence, current_session_id=session_id))
        assert default["count"] == 0

        recovered = json.loads(session_search(
            query="EXACT_TOOL_RECOVERY_MARKER", role_filter="tool", detail="full",
            persistence=persistence, current_session_id=session_id))
        assert recovered["count"] == 1
        hit = recovered["results"][0]
        assert hit["session_id"] == session_id
        assert hit["matched_role"] == "tool"
        assert hit["detail"] == "full"
        assert any(message["role"] == "tool" and marker in message["content"] for message in hit["messages"])


def _emitted_session_search_kwargs(pointer: str, query: str) -> dict:
    """The keyword arguments of the ``session_search(...)`` call a recovery pointer tells the model to
    make, with its placeholder query (``'<keywords>'`` or ``...``) filled in."""
    import ast

    start = pointer.index("session_search(")
    depth, end = 0, None
    for i, ch in enumerate(pointer[start:], start):
        depth += ch == "("
        depth -= ch == ")"
        if ch == ")" and depth == 0:
            end = i + 1
            break
    call = ast.parse(pointer[start:end], mode="eval").body
    kwargs = {kw.arg: kw.value.value for kw in call.keywords}
    if kwargs.get("query") in (Ellipsis, "<keywords>"):
        kwargs["query"] = query
    return kwargs


class TestCompactionRecoveryPointersRecover:
    """The call each compaction recovery pointer emits must actually return the compacted detail when the
    model makes it verbatim, under the runtime's own ``current_session_id`` (#99568). Asserting on the
    pointer text alone let a pointer that selects READ mode, which ignores the query, pass review.
    Newer sessions matching the same keywords, and live rows of the session itself, compete for the
    results; several archived values must all come back, not just the best-ranked one."""

    def _compacted_session(self, db):
        sid = "s_recover"
        seed_session(db, sid, "cli")
        seed_messages(db, sid, {"role": "user", "content": "Remember the port: PORTMARK_7741"},
                      {"role": "assistant", "content": "Noted the port."},
                      {"role": "tool", "content": "build log\n" * 200 + "fatal: TOOLMARK_0923", "tool_name": "terminal"},
                      {"role": "tool", "content": "relay TOOLMARK_0923 second value 2222", "tool_name": "terminal"})
        db.messages.compact(sid, [NewMessage.from_live(m) for m in [
            {"role": "user", "content": "[CONTEXT COMPACTION] earlier turns summarized"},
            {"role": "assistant", "content": "Summary: a port was noted and a build failed."},
        ]])
        for i in range(320):  # live rows of the same session ranking above the archive
            seed_messages(db, sid, {"role": "assistant", "content": f"PORTMARK_7741 step {i} PORTMARK_7741"})
        for i in range(6):
            other = f"s_other{i}"
            seed_session(db, other, "cli")
            seed_messages(db, other, {"role": "user", "content": "PORTMARK_7741 " * 20},
                          {"role": "tool", "content": "TOOLMARK_0923 " * 20, "tool_name": "terminal"})
        return sid

    @staticmethod
    def _recovered(result: dict, sid: str, marker: str) -> bool:
        return any(hit["session_id"] == sid and marker in json.dumps(hit) for hit in result.get("results", []))

    def test_the_summary_footer_call_recovers_compacted_turns_and_tool_output(self, db, persistence):
        from agent.compaction.context_compressor import _build_recovery_footer

        sid = self._compacted_session(db)
        footer = _build_recovery_footer(sid, region_len=10)
        for query, marker in (("PORTMARK_7741", "Remember the port: PORTMARK_7741"),
                              ("TOOLMARK_0923", "fatal: TOOLMARK_0923"), ("TOOLMARK_0923", "second value 2222")):
            kwargs = _emitted_session_search_kwargs(footer, query)
            result = json.loads(session_search(**kwargs, persistence=persistence, current_session_id=sid))
            assert result["mode"] == "discover"
            assert self._recovered(result, sid, marker), (marker, result)
            assert {r["session_id"] for r in result["results"]} == {sid}

    def test_the_summary_footer_promises_reasoning_only_if_its_call_returns_it(self, db, persistence):
        """Stored reasoning is not part of search results, so the footer must not send the model looking for it."""
        from agent.compaction.context_compressor import _build_recovery_footer

        sid = "s_thinking"
        seed_session(db, sid, "cli")
        seed_messages(db, sid, {"role": "user", "content": "USERMARK_11 fix the copy"},
                      {"role": "assistant", "content": "PROSEMARK_22 checking the widget",
                       "reasoning": "REASONMARK_33 wrap it", "reasoning_content": "REASONMARK_33 wrap it"},
                      {"role": "tool", "content": "TOOLMARK_44 exit 1", "tool_name": "terminal"})
        _compact(db, sid)
        footer = _build_recovery_footer(sid, region_len=3)

        def recovered(query, marker):
            kwargs = _emitted_session_search_kwargs(footer, query)
            return self._recovered(json.loads(session_search(
                **kwargs, persistence=persistence, current_session_id=sid)), sid, marker)

        for marker in ("USERMARK_11", "PROSEMARK_22", "TOOLMARK_44"):
            assert recovered(marker, marker), marker
        reasoning_returned = recovered("REASONMARK_33", "REASONMARK_33") or recovered("PROSEMARK_22", "REASONMARK_33")
        assert ("reasoning" in footer.lower()) == reasoning_returned, footer

    def test_the_demoted_tool_stub_call_recovers_the_tool_output(self, db, persistence):
        """Lean demotion stubs a CARRIED-TAIL tool result: the live copy is the stub (same message_uid) and the
        only full text is the superseded original (active=0, compacted=0), not a compacted=1 row."""
        from agent.compaction.context_compressor import _rewritten
        from agent.compaction.attempt import _lean_recovery_stub
        from persistence.conversation.messages import ConversationRequest

        sid = "s_tail"
        seed_session(db, sid, "cli")
        seed_messages(db, sid, {"role": "user", "content": "deploy it"},
                      {"role": "tool", "content": "deploy log\n" * 200 + "fatal: TAILMARK_3141", "tool_name": "terminal"})
        live = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(include_row_ids=True))]
        stub = _lean_recovery_stub("terminal", 3200, sid)
        db.messages.compact(sid, [NewMessage.from_live(m) for m in [
            {"role": "user", "content": "[CONTEXT COMPACTION] s"}, *live[:-1], _rewritten(live[-1], stub)]],
            carried_tail_count=len(live))
        kwargs = _emitted_session_search_kwargs(stub, "TAILMARK_3141")
        result = json.loads(session_search(**kwargs, persistence=persistence, current_session_id=sid))
        assert self._recovered(result, sid, "fatal: TAILMARK_3141"), result
        hit = next(r for r in result["results"] if r["session_id"] == sid)
        scrolled = json.loads(session_search(session_id=sid, around_message_id=hit["match_message_id"],
                                             persistence=persistence, current_session_id=sid))
        assert scrolled["mode"] == "scroll", scrolled
        # A later compaction archives the stub; the full original must stay recoverable.
        db.messages.compact(sid, [NewMessage.from_live({"role": "user", "content": "[CONTEXT COMPACTION] again"})])
        result = json.loads(session_search(**kwargs, persistence=persistence, current_session_id=sid))
        assert self._recovered(result, sid, "fatal: TAILMARK_3141"), result
        # The full text is not tied to the caller: another session, and a compression continuation
        # searching its lineage, reach the same superseded original.
        # A later ordinary match in the same session, for the date-order check below.
        seed_messages(db, sid, {"role": "tool", "content": "later TAILMARK_3141 echo", "tool_name": "terminal"})
        db.sessions.end(sid, "compression")
        seed_session(db, "s_tail_tip", "cli", parent_session_id=sid)
        for caller, target in ((None, sid), ("s_unrelated", sid), ("s_tail_tip", "s_tail_tip")):
            result = json.loads(session_search(**{**kwargs, "session_id": target}, persistence=persistence,
                                               current_session_id=caller))
            assert self._recovered(result, sid, "fatal: TAILMARK_3141"), (caller, result)
        # The added originals keep the requested date order: sort="oldest" limit=1 returns the
        # original, not the later ordinary row.
        result = json.loads(session_search(**{**kwargs, "session_id": "s_tail_tip", "sort": "oldest", "limit": 1},
                                           persistence=persistence, current_session_id="s_tail_tip"))
        assert [r["session_id"] for r in result["results"]] == [sid], result
        assert "deploy log" in result["results"][0]["snippet"] and "later" not in result["results"][0]["snippet"], result

    def test_the_footer_call_recovers_an_archived_image_turn_caption(self, db, persistence):
        from agent.compaction.context_compressor import _build_recovery_footer

        sid = "s_image"
        seed_session(db, sid, "cli")
        seed_messages(db, sid, {"role": "user", "content": [
            {"type": "text", "text": "the dashboard CAPTIONMARK_88 is broken"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
            {"role": "assistant", "content": "looking"})
        _compact(db, sid)
        kwargs = _emitted_session_search_kwargs(_build_recovery_footer(sid, region_len=2), "CAPTIONMARK_88")
        result = json.loads(session_search(**kwargs, persistence=persistence, current_session_id=sid))
        assert self._recovered(result, sid, "CAPTIONMARK_88"), result

    def test_own_echo_does_not_block_or_relaxed_retry(self, db, persistence):
        # The asking session's own rows (its prompt, the query it just wrote) are often the
        # only rows that contain EVERY query word. They are skipped as live context, so the
        # search must still fall back to any-word matching instead of returning nothing.
        _seed_modpack_sessions(db)
        seed_session(db, "s_live", "cli")
        seed_messages(db, "s_live", {"role": "user", "content": "recall the neoforge spawning pipeline decision"})
        result = json.loads(session_search(query="neoforge spawning pipeline decision", db=db,
                                           persistence=persistence, current_session_id="s_live"))
        sids = {r["session_id"] for r in result["results"]}
        assert "s_live" not in sids
        assert sids & {"s_oldest", "s_newest"}, result
        assert result["relaxed_from"] == "neoforge spawning pipeline decision"

    def test_prior_search_call_is_not_a_content_match(self, db, persistence):
        # An earlier session that only *ran* the same session_search holds every query word
        # in its tool_calls JSON. It must not count as history, or it shadows the real
        # sessions and blocks the any-word retry.
        _seed_modpack_sessions(db)
        seed_session(db, "s_echo", "cli")
        seed_messages(db, "s_echo", {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function", "function": {
                "name": "session_search",
                "arguments": json.dumps({"query": "neoforge spawning pipeline decision"})}}]})
        db.sessions.end("s_echo", "user_exit")
        result = json.loads(session_search(query="neoforge spawning pipeline decision", db=db,
                                           persistence=persistence))
        sids = {r["session_id"] for r in result["results"]}
        assert "s_echo" not in sids
        assert sids & {"s_oldest", "s_newest"}, result

    def test_deferred_action_is_history_not_search_echo(self, db, persistence):
        # tool_call is the ordinary bridge for deferred work, not just searches.
        # An earlier file write can hold the only searchable record of the work.
        query = "neoforge spawning pipeline decision"
        seed_session(db, "s_action", "cli")
        seed_messages(db, "s_action", {"role": "assistant", "content": "", "tool_calls": [{
            "id": "action", "type": "function", "function": {
                "name": "tool_call", "arguments": json.dumps({"calls": [{
                    "name": "write_file", "arguments": {"path": "notes/pipeline.md", "content": query}}]})}}]})
        db.sessions.end("s_action", "user_exit")
        seed_session(db, "s_echo", "cli")
        seed_messages(db, "s_echo", {"role": "assistant", "content": "", "tool_calls": [{
            "id": "lookup", "type": "function", "function": {
                "name": "tool_call", "arguments": json.dumps({"calls": [{
                    "name": "session_search", "arguments": {"query": query}}]})}}]})
        db.sessions.end("s_echo", "user_exit")

        result = json.loads(session_search(query=query, sort="newest", db=db, persistence=persistence))
        assert result["success"] is True
        assert [hit["session_id"] for hit in result["results"]] == ["s_action"], result


class TestDiscoverySort:
    def test_sort_newest_orders_by_recency(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="modpack", limit=3, sort="newest", db=db, persistence=persistence))
        # First result should be the most recent session
        first = result["results"][0]
        assert first["session_id"] == "s_newest" or "Newest" in (first.get("title") or "")

    def test_sort_oldest_orders_by_age(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="modpack", limit=3, sort="oldest", db=db, persistence=persistence))
        first = result["results"][0]
        assert first["session_id"] == "s_oldest"


# =========================================================================
# Scroll shape (session_id + around_message_id)
# =========================================================================

class TestScrollShape:
    def test_scroll_returns_anchored_window_without_bookends(self, db, persistence):
        _seed_modpack_sessions(db)
        # Get an anchor first via discovery
        disc = json.loads(session_search(query="modpack", limit=1, db=db, persistence=persistence))
        anchor_sid = disc["results"][0]["session_id"]
        anchor_mid = disc["results"][0]["match_message_id"]

        # Now scroll
        result = json.loads(session_search(
            session_id=anchor_sid, around_message_id=anchor_mid, window=2, db=db, persistence=persistence
        ))
        assert result["success"] is True
        assert result["mode"] == "scroll"
        # Scroll shape has no bookends
        assert "bookend_start" not in result
        assert "bookend_end" not in result
        # The anchor is in the window and flagged
        anchor_in_window = [m for m in result["messages"] if m["id"] == anchor_mid]
        assert len(anchor_in_window) == 1
        assert anchor_in_window[0].get("anchor") is True

    def test_scroll_window_clamped_to_20(self, db, persistence):
        _seed_modpack_sessions(db)
        disc = json.loads(session_search(query="modpack", limit=1, db=db, persistence=persistence))
        anchor_sid = disc["results"][0]["session_id"]
        anchor_mid = disc["results"][0]["match_message_id"]
        result = json.loads(session_search(
            session_id=anchor_sid, around_message_id=anchor_mid, window=999, db=db, persistence=persistence
        ))
        assert result["window"] == 20

    def test_guessed_anchor_between_ids_scrolls_to_the_nearest_message(self, db, persistence):
        """Message ids are global: a model reaching for the middle of a truncated read guesses an id
        between two of the session's. Main failed it ('not in session_id'); now it scrolls there."""
        seed_session(db, "s_a", "cli")
        seed_session(db, "s_b", "cli")
        first = seed_messages(db, "s_a", {"role": "user", "content": "alpha one"})[0]
        foreign = seed_messages(db, "s_b", {"role": "user", "content": "other session"})[0]
        after = seed_messages(db, "s_a", {"role": "assistant", "content": "alpha two"})[0]
        tail = seed_messages(db, "s_a", {"role": "user", "content": "alpha three"})[0]
        for guess, expected in ((foreign, after), (tail + 10_000, tail)):
            result = json.loads(session_search(session_id="s_a", around_message_id=guess, persistence=persistence))
            assert result["success"] is True, result
            assert result["around_message_id"] == expected and "nearest" in result["warning"]
            assert {m["id"] for m in result["messages"]} == {first, after, tail}

    def test_scroll_and_discovery_cap_tool_output_but_keep_the_answer(self, db, persistence):
        """Stored tool-call arguments and tool rows were returned uncapped: one real 8-result discovery
        was 152K chars, 118K of it tool_calls JSON, and scrolls spilled past the result budget."""
        seed_session(db, "s1", "cli")
        for i in range(10):
            seed_messages(db, "s1", {"role": "assistant", "content": "x" * 50, "tool_calls": [{
                "id": f"c{i}", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": "y" * 20000})}}]},
                {"role": "tool", "content": "z" * 30000, "tool_call_id": f"c{i}"})
        anchor = seed_messages(db, "s1", {"role": "assistant", "content": "The answer is TEAL-HERON-4417. " + "a" * 9000
                                          + " TAIL-DETAIL-88", "tool_calls": [{"id": "ca", "type": "function", "function": {
                                              "name": "terminal", "arguments": json.dumps({"command": "b" * 5000 + "ARGS-END"})}}]})[0]
        seed_messages(db, "s1", *({"role": "tool", "content": "w" * 30000, "tool_call_id": "c9"} for _ in range(10)))
        out = session_search(session_id="s1", around_message_id=anchor, window=20, persistence=persistence)
        disc = session_search(query="TEAL-HERON-4417 OR terminal", role_filter="user,assistant", limit=5,
                              detail="full", persistence=persistence)
        assert len(out) < 60_000 and len(disc) < 60_000, (len(out), len(disc))
        # The requested message comes back whole (scroll is the full-retrieval shape); only neighbours are cut.
        anchor_row = next(m for m in json.loads(out)["messages"] if m.get("anchor"))
        assert anchor_row["content"].endswith("TAIL-DETAIL-88") and not anchor_row.get("content_truncated")
        assert anchor_row["tool_calls"][0]["function"]["arguments"].endswith('ARGS-END"}')
        rows = [m for m in json.loads(out)["messages"] if not m.get("anchor")]
        rows += [m for r in json.loads(disc)["results"] for m in r["messages"]]
        assert all(len(c["function"]["arguments"]) <= 2001 for m in rows for c in m.get("tool_calls") or [])

    def test_scroll_rejects_active_delegation_child_in_current_lineage(self, db, persistence):
        seed_session(db, "s_current", "cli")
        seed_session(
            db,
            "s_delegate",
            "delegate",
            parent_session_id="s_current",
        )
        mid = seed_messages(db, "s_delegate", {
            "role": "assistant",
            "content": "live delegated result",
        })[0]

        result = json.loads(session_search(
            session_id="s_delegate", around_message_id=mid, db=db, persistence=persistence,
            current_session_id="s_current",
        ))

        assert result["success"] is False
        assert "current session" in result.get("error", "").lower()


class TestScrollPattern:
    """The forward/backward scroll loop using tool output."""

    def test_scroll_forward_from_last_id(self, db, persistence):
        # Long session
        seed_session(db, "s_long", "cli")
        ids = []
        for i in range(20):
            ids.append(seed_messages(db, "s_long", {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"long session msg {i}",
            })[0])

        v1 = json.loads(session_search(
            session_id="s_long", around_message_id=ids[5], window=3, db=db, persistence=persistence
        ))
        last_id = v1["messages"][-1]["id"]
        v2 = json.loads(session_search(
            session_id="s_long", around_message_id=last_id, window=3, db=db, persistence=persistence
        ))
        # Forward scroll: v2 should reach further than v1
        assert max(m["id"] for m in v2["messages"]) > max(m["id"] for m in v1["messages"])
        # Boundary id appears in both
        assert last_id in [m["id"] for m in v1["messages"]]
        assert last_id in [m["id"] for m in v2["messages"]]


# =========================================================================
# Shape precedence
# =========================================================================

class TestShapePrecedence:
    def test_scroll_args_beat_query(self, db, persistence):
        _seed_modpack_sessions(db)
        disc = json.loads(session_search(query="modpack", limit=1, db=db, persistence=persistence))
        anchor_sid = disc["results"][0]["session_id"]
        anchor_mid = disc["results"][0]["match_message_id"]
        # Pass both query and scroll args — scroll should win
        result = json.loads(session_search(
            query="modpack",  # would normally trigger discovery
            session_id=anchor_sid, around_message_id=anchor_mid, db=db, persistence=persistence,
        ))
        assert result["mode"] == "scroll"


    def test_session_id_without_anchor_reads(self, db, persistence):
        _seed_modpack_sessions(db)
        # session_id alone (no anchor, no query) → read shape, not browse.
        result = json.loads(session_search(session_id="s_oldest", db=db, persistence=persistence))
        assert result["mode"] == "read"


# =========================================================================
# Read shape — dump a whole session by id (serves @session links)
# =========================================================================

class TestReadShape:
    def test_read_returns_full_session(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(session_id="s_oldest", db=db, persistence=persistence))
        assert result["success"] is True
        assert result["mode"] == "read"
        assert result["session_id"] == "s_oldest"
        assert result["message_count"] == 5
        assert result["truncated"] is False
        assert len(result["messages"]) == 5
        assert result["session_meta"]["title"] == "Building the Modpack"

    def test_read_strips_ansi_sequences_from_messages(self, db, persistence):
        seed_session(db, "s_ansi", "cli")
        seed_messages(db, "s_ansi", {"role": "user", "content": "plain"})
        seed_messages(db, "s_ansi", {
            "role": "assistant",
            "content": "\u001b[31mred text\u001b[0m and more",
        })
        result = json.loads(session_search(session_id="s_ansi", db=db, persistence=persistence))
        assert result["success"] is True
        rendered = [m["content"] for m in result["messages"] if m.get("content")]
        assert any(text == "red text and more" for text in rendered)
        assert all("\u001b" not in text for text in rendered)

    def test_read_truncates_large_session(self, db, persistence):
        seed_session(db, "s_big", "cli")
        for i in range(50):
            seed_messages(db, "s_big", {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"})
        result = json.loads(session_search(session_id="s_big", db=db, persistence=persistence))
        assert result["mode"] == "read"
        assert result["message_count"] == 50
        assert result["truncated"] is True
        assert len(result["messages"]) < 50

    def test_read_caps_oversized_message_content(self, db, persistence):
        # #114344: a huge archived tool result stored as a message must not come
        # back whole on the read shape - discovery/scroll already cap (#69334).
        seed_session(db, "s_huge", "cli")
        seed_messages(db, "s_huge", {"role": "user", "content": "run it"})
        seed_messages(db, "s_huge", {"role": "assistant", "content": "x" * 80_000})
        seed_messages(db, "s_huge", {"role": "user", "content": "thanks"})
        result = json.loads(session_search(session_id="s_huge", db=db, persistence=persistence))
        assert result["mode"] == "read"
        assert result["truncated"] is False  # 3 messages, count-wise it all fits
        big = next(m for m in result["messages"] if m.get("content_truncated"))
        assert len(big["content"]) <= 2001  # read cap (2000) plus ellipsis
        assert big["original_content_chars"] == 80_000
        assert sum(len(m.get("content") or "") for m in result["messages"]) < 5_000

    def test_title_match_entry_caps_content_like_fts_hits(self, db, persistence):
        """A session-title match is a discovery entry: bookends 1200, window 4000, same as FTS hits."""
        seed_session(db, "s_titled", "cli")
        db.sessions.set_title("s_titled", "quasar ledger reconciliation")
        seed_messages(db, "s_titled", {"role": "user", "content": "reconcile the quasar ledger"})
        seed_messages(db, "s_titled", {"role": "tool", "content": "y" * 80_000})
        db.sessions.end("s_titled", "cli_exit")
        result = json.loads(session_search(query="quasar ledger reconciliation", db=db, persistence=persistence, detail="full"))
        entry = next(r for r in result["results"] if r["matched_role"] == "session_title")
        shaped = entry["bookend_start"] + entry["messages"] + entry["bookend_end"]
        big = [m for m in shaped if m.get("original_content_chars") == 80_000]
        assert big and all(m["content_truncated"] and len(m["content"]) <= 4001 for m in big)


# =========================================================================
# Session links — the value the agent writes to point the user at a session
# =========================================================================

def _linked_session_id(link: str) -> str:
    """Recover the session id from an `@session:[<profile>/]<id>` value."""
    assert link.startswith("@session:"), link
    value = link[len("@session:"):]

    return value.rsplit("/", 1)[-1]


class TestSessionLink:
    def test_link_carries_the_named_profile(self):
        assert _session_link("s_oldest", "work") == "@session:work/s_oldest"


    def test_every_discovery_result_links_to_its_own_session(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="modpack", limit=5, db=db, persistence=persistence))

        assert result["results"]
        for entry in result["results"]:
            assert _linked_session_id(entry["link"]) == entry["session_id"]


# =========================================================================
# Cross-profile read — `profile` swaps in another profile's DB (read-only)
# =========================================================================

class TestCrossProfileRead:
    def _patch_profiles(self, monkeypatch, home, exists=True):
        from hermes_cli import profiles as profiles_mod
        monkeypatch.setattr(profiles_mod, "normalize_profile_name", lambda n: n)
        monkeypatch.setattr(profiles_mod, "validate_profile_name", lambda n: None)
        monkeypatch.setattr(profiles_mod, "profile_exists", lambda n: exists)
        monkeypatch.setattr(profiles_mod, "get_profile_dir", lambda n: home)

    def test_bare_id_never_reads_another_profiles_store(self, db, persistence, tmp_path, monkeypatch):
        # #106761: profiles are isolated islands. A bare id that misses the caller's
        # store must NOT be located by scanning every other profile's state.db.
        other_home = tmp_path / "asdf_home"
        other_home.mkdir()
        other = storage_handle(other_home)
        seed_session(other, "s_far", "cli")
        seed_messages(other, "s_far", {"role": "user", "content": "secret"})

        from collections import namedtuple
        from hermes_cli import profiles as profiles_mod
        Info = namedtuple("Info", "name path")
        monkeypatch.setattr(profiles_mod, "get_profile_dir", lambda n: tmp_path / "default_home")
        monkeypatch.setattr(profiles_mod, "list_profiles", lambda: [Info("asdf", other_home)])

        result = json.loads(session_search(session_id="s_far", db=db, persistence=persistence))
        assert result["success"] is False
        assert "messages" not in result and "secret" not in json.dumps(result)

        # Naming the owning profile is still the sanctioned cross-profile read.
        self._patch_profiles(monkeypatch, other_home)
        named = json.loads(session_search(session_id="s_far", profile="asdf", db=db, persistence=persistence))
        assert named["success"] is True and named["message_count"] == 1

    def test_combined_value_autosplits(self, db, persistence, tmp_path, monkeypatch):
        # Agent passed the raw "@session:<profile>/<id>" value as session_id with
        # no separate profile — the tool should recover both.
        other_home = tmp_path / "other_home"
        other_home.mkdir()
        other = storage_handle(other_home)
        seed_session(other, "s_other", "cli")
        seed_messages(other, "s_other", {"role": "user", "content": "hi"})

        self._patch_profiles(monkeypatch, other_home)

        # Every permutation the model might send must resolve to (asdf, s_other).
        for kwargs in (
            {"session_id": "asdf/s_other"},                    # full value, no profile
            {"session_id": "asdf/s_other", "profile": "asdf"},  # full value AND profile
            {"session_id": "s_other", "profile": "asdf"},       # bare id + profile
        ):
            result = json.loads(session_search(db=db, persistence=persistence, **kwargs))
            assert result["success"] is True, kwargs
            assert result["mode"] == "read"
            assert result["session_id"] == "s_other"


# =========================================================================
# Cron demotion in discover ranking (#19434)
# =========================================================================

class TestCronDemotion:
    def _seed_cron_and_interactive(self, db):
        """One interactive (telegram) session and several cron sessions, all
        matching the same query. Cron rows accumulate repetitive vocabulary
        and out-number the user's single interactive session — the live-data
        symptom in #19434.
        """
        now = int(time.time())
        # Interactive user session — older, so it loses on bare recency too.
        seed_session(db, "s_user", "telegram")
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?",
            (now - 90000, "s_user"),
        ))
        seed_messages(db, "s_user", {"role": "user", "content": "how is the venom project going"})
        seed_messages(db, "s_user", {"role": "assistant", "content": "The venom project shipped its first milestone."})
        # Several cron sessions, all newer and all stuffed with the same terms.
        for i in range(8):
            sid = f"cron_{i}"
            seed_session(db, sid, "cron")
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET started_at = ? WHERE id = ?",
                (now - 1000 - i, sid),
            ))
            seed_messages(db, sid, {"role": "user", "content": "venom project daily status"})
            seed_messages(db, sid, {"role": "assistant", "content": "venom project venom project venom summary"})

    def test_interactive_session_surfaces_above_cron(self, db, persistence):
        self._seed_cron_and_interactive(db)
        result = json.loads(session_search(query="venom project", limit=1, db=db, persistence=persistence))
        assert result["success"] is True
        assert result["count"] == 1
        # With cron drowning FTS, bare BM25/recency would return a cron_* hit.
        # Demotion must put the user's interactive session first.
        assert result["results"][0]["source"] == "telegram"
        assert result["results"][0]["session_id"] == "s_user"

    def test_cron_still_reachable_when_only_match(self, db, persistence):
        """Demotion must not exclude cron — when only cron matches, it still
        comes back."""
        now = int(time.time())
        seed_session(db, "cron_only", "cron")
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?",
            (now - 500, "cron_only"),
        ))
        seed_messages(db, "cron_only", {"role": "user", "content": "quarterly archive sweep"})
        seed_messages(db, "cron_only", {"role": "assistant", "content": "Archive sweep complete."})
        result = json.loads(session_search(query="archive sweep", db=db, persistence=persistence))
        assert result["success"] is True
        assert result["count"] == 1
        assert result["results"][0]["source"] == "cron"


# =========================================================================
# Compaction summary filtering (#43175)
# =========================================================================

class TestCompactionSummaryFiltering:
    """session_search discovery must exclude compaction handoffs from bookends."""

    def test_is_compaction_summary_detects_prefix(self):
        from tools.session_search_tool import _is_compaction_summary
        assert _is_compaction_summary("[CONTEXT COMPACTION — REFERENCE ONLY] foo")
        assert _is_compaction_summary("[CONTEXT SUMMARY]: old summary")
        assert not _is_compaction_summary("Hello, how can I help?")
        assert not _is_compaction_summary("")
        assert not _is_compaction_summary(None)

    def test_compaction_summary_excluded_from_bookend_start(self, db, persistence):
        """Compaction handoff in bookend_start position must be filtered out."""
        seed_session(db, "s_compact", "cli")
        # First message: a compaction handoff (should be filtered)
        seed_messages(db, "s_compact", {
            "role": "user",
            "content": "[CONTEXT COMPACTION — REFERENCE ONLY] "
            "Earlier turns were compacted into the summary below. " + "x" * 50000,
        })
        # Second message: normal user message
        seed_messages(db, "s_compact", {"role": "user", "content": "Fix the zorgblat rendering bug"})
        # Padding messages to push window away from session start (so bookend has room)
        for i in range(10):
            seed_messages(db, "s_compact", {"role": "user", "content": f"setup step {i}"})
            seed_messages(db, "s_compact", {"role": "assistant", "content": f"setup done {i}"})
        # Match target: uses a unique term so FTS5 anchors here, not at the start
        seed_messages(db, "s_compact", {"role": "user", "content": "investigate the frobnitz mob spawning in KubeJS"})
        seed_messages(db, "s_compact", {
            "role": "assistant",
            "content": "I'll look into the frobnitz mob spawning issue.",
        })
        # Tail messages
        for i in range(5):
            seed_messages(db, "s_compact", {"role": "user", "content": f"tail {i}"})
            seed_messages(db, "s_compact", {"role": "assistant", "content": f"done tail {i}"})

        result = json.loads(session_search(query="frobnitz mob spawning", db=db, persistence=persistence, limit=1))
        assert result["success"] is True
        assert len(result["results"]) >= 1
        entry = result["results"][0]
        # bookend_start must NOT contain the compaction handoff
        for msg in entry.get("bookend_start", []):
            assert "[CONTEXT COMPACTION" not in (msg.get("content") or "")
        # The normal message should still be present in bookend_start
        bookend_contents = [m.get("content", "") for m in entry.get("bookend_start", [])]
        assert any("zorgblat" in c for c in bookend_contents)


# =========================================================================
# Compression-aware discovery (#6256)
#
# After compression (in-place compaction or legacy rotation), pre-compaction
# content is no longer in the live context but MUST stay discoverable via
# session_search. The old code skipped any FTS hit on the current session or
# lineage, creating a "memory black hole". Delegation children must STAY
# excluded — their content is still visible to the parent agent.
# =========================================================================

class TestResolveToParent:
    """Unit tests for _resolve_to_parent's compression-aware tuple return."""

    def test_legacy_rotation_detects_compression(self, db, persistence):
        """Parent ended with end_reason='compression', child has parent_session_id."""
        seed_session(db, "s_parent", "cli")
        db.sessions.end("s_parent", "compression")
        seed_session(db, "s_child", "cli", parent_session_id="s_parent")
        root, has_compression = _resolve_to_parent(persistence, "s_child")
        assert root == "s_parent"
        assert has_compression is True


    def test_chain_with_mixed_edges(self, db, persistence):
        """Compression grandparent → parent → child (no end_reason on parent)."""
        seed_session(db, "s_gp", "cli")
        db.sessions.end("s_gp", "compression")
        seed_session(db, "s_p", "cli", parent_session_id="s_gp")
        # s_p does NOT end with compression — but ancestor s_gp does
        seed_session(db, "s_c", "cli", parent_session_id="s_p")
        root, has_compression = _resolve_to_parent(persistence, "s_c")
        assert root == "s_gp"
        assert has_compression is True


class TestIsCompactedMessage:
    """Unit tests for the _is_compacted_message helper."""

    def test_active_message_returns_false(self, db, persistence):
        seed_session(db, "s1", "cli")
        mid = seed_messages(db, "s1", {"role": "user", "content": "hello"})[0]
        assert _is_compacted_message(persistence, mid) is False

class TestInPlaceCompactionDiscovery:
    """In-place compaction: archived turns on the SAME session_id must be
    discoverable from the current session."""

    def test_archived_content_discoverable_after_compaction(self, db, persistence):
        """The core regression: pre-compaction content on the current session
        must surface in discovery even though raw_sid == current_session_id."""
        seed_session(db, "s_compact", "cli")
        seed_messages(db, "s_compact", {
            "role": "user",
            "content": "The spectral phoenix only spawns during full moons",
        })
        seed_messages(db, "s_compact", {
            "role": "assistant",
            "content": "Spectral phoenix requires moonstone bait",
        })
        db.messages.compact("s_compact", [NewMessage.from_live(m) for m in [
            {"role": "user", "content": "Summary: spectral phoenix discussed"},
            {"role": "assistant", "content": "Acknowledged spectral phoenix info"},
        ]])

        result = json.loads(session_search(
            query="spectral phoenix", db=db, persistence=persistence, current_session_id="s_compact",
        ))
        assert result["success"] is True
        assert result["count"] >= 1
        # The hit should be from the same session (archived rows)
        hit = result["results"][0]
        assert hit["session_id"] == "s_compact"

    def test_live_content_still_filtered_on_current_session(self, db, persistence):
        """Non-compacted (active) content on the current session stays filtered."""
        seed_session(db, "s_live", "cli")
        seed_messages(db, "s_live", {"role": "user", "content": "crystal golem farming route"})
        result = json.loads(session_search(
            query="crystal golem", db=db, persistence=persistence, current_session_id="s_live",
        ))
        assert result["count"] == 0


class TestLegacyRotationDiscovery:
    """Legacy rotation: parent session ended with end_reason='compression',
    child session created. Parent's pre-compaction content must be discoverable
    from the child."""

    def test_compression_parent_discoverable_from_child(self, db, persistence):
        seed_session(db, "s_parent", "cli")
        seed_messages(db, "s_parent", {
            "role": "user",
            "content": "The void crystal mining requires diamond pickaxe",
        })
        seed_messages(db, "s_parent", {
            "role": "assistant",
            "content": "Void crystal found in the deep caverns",
        })
        db.sessions.end("s_parent", "compression")

        seed_session(db, "s_child", "cli", parent_session_id="s_parent")
        seed_messages(db, "s_child", {"role": "user", "content": "Continue void crystal work"})

        result = json.loads(session_search(
            query="void crystal", db=db, persistence=persistence, current_session_id="s_child",
        ))
        assert result["success"] is True
        assert result["count"] >= 1
        sids = [r["session_id"] for r in result["results"]]
        assert "s_parent" in sids


class TestDelegationExclusion:
    """Delegation children (delegate_task) must STAY excluded — their content
    is still visible to the parent agent. parent_session_id is set but the
    parent does NOT have end_reason='compression'."""

    def test_delegation_parent_excluded_from_child(self, db, persistence):
        """Child can see its own content but parent's live content stays
        excluded (it's in context via delegation)."""
        seed_session(db, "s_parent", "cli")
        seed_messages(db, "s_parent", {
            "role": "user",
            "content": "nebula deployment infrastructure setup",
        })
        seed_messages(db, "s_parent", {
            "role": "assistant",
            "content": "Nebula deployment configured successfully",
        })

        seed_session(db, "s_child", "cli", parent_session_id="s_parent")
        seed_messages(db, "s_child", {
            "role": "user",
            "content": "delegated nebula deployment subtask",
        })

        result = json.loads(session_search(
            query="nebula deployment", db=db, persistence=persistence, current_session_id="s_child",
        ))
        assert result["count"] == 0


# =========================================================================
# Both layers together: discovery scope (#63144) × bookend bounding (#69334)
#
# Compaction touches two independent layers of session_search:
#   1. Discovery scope — compaction-archived rows on the current session must
#      surface in discovery (this PR).
#   2. Content bounding — bookends must exclude generated compaction handoff
#      summaries and cap message content length (#43175 / #69334).
# A compacted session exercises both at once: its archived content is the FTS
# hit, while the compaction summary row it produced sits at the session tail,
# exactly where bookend_end is sampled.
# =========================================================================

class TestCompactionDiscoveryBothLayers:
    """Compacted-session content is discoverable AND its bookends still
    exclude compaction summaries / cap content length."""

    def _seed_compacted_session(self, db):
        seed_session(db, "s_both", "cli")
        # Long normal opening — exercises the 1200-char bookend cap.
        seed_messages(db, "s_both", {
            "role": "user",
            "content": "Kick off the obsidian gateway migration. " + "o" * 5000,
        })
        seed_messages(db, "s_both", {
            "role": "assistant",
            "content": "Starting the obsidian gateway migration plan.",
        })
        # Padding so the anchored window doesn't swallow the bookends.
        for i in range(10):
            seed_messages(db, "s_both", {"role": "user", "content": f"migration step {i}"})
            seed_messages(db, "s_both", {"role": "assistant", "content": f"migration step {i} done"})
        # The FTS match target — will be archived by compaction below.
        seed_messages(db, "s_both", {
            "role": "user",
            "content": "the obsidian gateway needs a quartz keystone to activate",
        })
        seed_messages(db, "s_both", {
            "role": "assistant",
            "content": "Noted: quartz keystone required for the obsidian gateway.",
        })
        for i in range(5):
            seed_messages(db, "s_both", {"role": "user", "content": f"wrap-up {i}"})
            seed_messages(db, "s_both", {"role": "assistant", "content": f"wrapped {i}"})
        # Compact in place: everything above becomes active=0/compacted=1 and
        # the handoff summary is inserted as the new live tail.
        db.messages.compact("s_both", [NewMessage.from_live(m) for m in [
            {"role": "user",
             "content": "[CONTEXT COMPACTION — REFERENCE ONLY] "
                        "Earlier turns were compacted into this summary. " + "s" * 50000},
            {"role": "assistant", "content": "Continuing after compaction."},
        ]])

    def test_archived_hit_surfaces_with_bounded_summary_free_bookends(self, db, persistence):
        self._seed_compacted_session(db)

        result = json.loads(session_search(
            query="quartz keystone", db=db, persistence=persistence, current_session_id="s_both",
        ))

        # Layer 1 — discovery scope: the archived (active=0, compacted=1)
        # content on the CURRENT session must surface.
        assert result["success"] is True
        assert result["count"] >= 1
        entry = result["results"][0]
        assert entry["session_id"] == "s_both"

        # Layer 2a — summary exclusion: the compaction handoff row sits at the
        # session tail (freshly inserted by messages.compact), exactly where
        # bookend_end samples — it must be filtered out.
        for msg in entry.get("bookend_start", []) + entry.get("bookend_end", []):
            assert "[CONTEXT COMPACTION" not in (msg.get("content") or "")

        # Layer 2b — content caps: bookends ≤1200 chars, window ≤4000 chars.
        for msg in entry.get("bookend_start", []) + entry.get("bookend_end", []):
            assert len(msg.get("content") or "") <= 1210
        for msg in entry.get("messages", []):
            assert len(msg.get("content") or "") <= 4010

        # The long-but-legitimate opening survives (capped, not dropped).
        bookend_contents = [m.get("content") or "" for m in entry.get("bookend_start", [])]
        assert any("obsidian gateway migration" in c for c in bookend_contents)


# =========================================================================
# Teknium review round 2: rewind exclusion + delegation-under-compression
# =========================================================================

class TestRewindExclusion:
    """Rewind/undo rows (active=0, compacted=0) must STAY hidden — only
    compaction archives (active=0, compacted=1) should surface."""

    def test_compacted_messages_still_surface_alongside_rewind(self, db, persistence):
        """On the same session: compacted rows surface, rewind rows don't."""
        seed_session(db, "s_mixed", "cli")
        # Message that will be compacted
        seed_messages(db, "s_mixed", {
            "role": "user",
            "content": "compaction archived content beta",
        })
        db.messages.compact("s_mixed", [NewMessage.from_live(m) for m in [
            {"role": "assistant", "content": "Summary of beta"},
        ]])
        # Now add a post-compaction message and rewind it
        mid2 = seed_messages(db, "s_mixed", {
            "role": "user",
            "content": "rewound content gamma",
        })[0]
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET active = 0, compacted = 0 WHERE id = ?",
            (mid2,),
        ))

        # Compacted content should be discoverable
        result_compact = json.loads(session_search(
            query="compaction archived content beta", db=db, persistence=persistence,
            current_session_id="s_mixed",
        ))
        assert result_compact["count"] >= 1

        # Rewound content should NOT be discoverable. The OR-relaxed zero-result
        # retry may legitimately surface OTHER active rows sharing the common term
        # "content"; the invariant is that the rewound row itself never comes back.
        result_rewind = json.loads(session_search(
            query="rewound content gamma", db=db, persistence=persistence,
            current_session_id="s_mixed",
        ))
        for entry in result_rewind["results"]:
            assert entry["match_message_id"] != mid2
            assert "gamma" not in (entry.get("snippet") or "").lower()


class TestLegacyContinuationPlusDelegation:
    """Regression: a delegation child created under a compression continuation
    must stay excluded — its content is still live to the parent agent.
    Only the compression-ended ancestor's content should surface."""

    def test_compression_parent_surfaces_but_delegate_child_excluded(self, db, persistence):
        """Setup: grandparent (compression) → parent (compression) → child
        (active, current session). A delegation grandchild is created under
        the parent. Searching from the child should find grandparent/parent
        content but NOT the delegation grandchild's content."""
        # Grandparent: compression-ended, has searchable content
        seed_session(db, "s_gp", "cli")
        seed_messages(db, "s_gp", {
            "role": "user",
            "content": "grandparent cosmic anomaly research data",
        })
        db.sessions.end("s_gp", "compression")

        # Parent: compression-ended continuation
        seed_session(db, "s_p", "cli", parent_session_id="s_gp")
        seed_messages(db, "s_p", {
            "role": "user",
            "content": "parent cosmic anomaly follow-up notes",
        })
        db.sessions.end("s_p", "compression")

        # Current session: active child
        seed_session(db, "s_current", "cli", parent_session_id="s_p")

        # Delegation child under s_p (not compression-ended)
        seed_session(db, "s_delegate", "cli", parent_session_id="s_p")
        seed_messages(db, "s_delegate", {
            "role": "assistant",
            "content": "delegated cosmic anomaly subtask results",
        })

        result = json.loads(session_search(
            query="cosmic anomaly", db=db, persistence=persistence,
            current_session_id="s_current",
        ))

        # Compression-ended ancestors should be discoverable
        sids = [r["session_id"] for r in result["results"]]
        assert "s_gp" in sids or "s_p" in sids

        # Delegation child must NOT appear
        assert "s_delegate" not in sids


# =========================================================================
# /new-reset lineage must stay discoverable (#85756)
#
# Gateway /new creates a child with parent_session_id and ends the parent
# with end_reason='session_reset'. That child carries no transcript, so the
# current-lineage exclusion (which assumes same-root content is already in
# context) goes blind: FTS hits in last-night's session are dropped, and
# browse hides every recent interactive row because they all have a parent.
# Delegation children (live parent, no end_reason) must stay excluded.
# =========================================================================

def _seed_gateway_new_reset_chain(db, *, needle="ibuprofen night-dose protocol"):
    """A → B → C gateway /new chain. C is the empty current session."""
    seed_session(
        db,
        "s_aug12",
        "telegram",
        session_key="tg:user:1",
    )
    seed_messages(db, "s_aug12", {"role": "user", "content": "older unrelated chat"})
    db.sessions.end("s_aug12", "session_reset")

    seed_session(
        db,
        "s_night",
        "telegram",
        parent_session_id="s_aug12",
        session_key="tg:user:1",
        model_config={"_reset_from": "s_aug12"},
    )
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET title = ? WHERE id = ?",
        ("Night ibuprofen plan", "s_night"),
    ))
    seed_messages(db, "s_night", {"role": "user", "content": f"Remember the {needle}"})
    seed_messages(db, "s_night", {
        "role": "assistant",
        "content": f"Noted {needle} at 21:00",
    })
    db.sessions.end("s_night", "session_reset")

    seed_session(
        db,
        "s_today",
        "telegram",
        parent_session_id="s_night",
        session_key="tg:user:1",
        model_config={"_reset_from": "s_night"},
    )
    return needle


class TestNewResetLineageDiscovery:
    """After /new, yesterday's session must be searchable from the empty child."""

    def test_session_reset_parent_discoverable_from_child(self, db, persistence):
        _seed_gateway_new_reset_chain(db)
        result = json.loads(session_search(
            query="ibuprofen", db=db, persistence=persistence, current_session_id="s_today",
        ))
        assert result["success"] is True
        assert result["count"] >= 1
        sids = [r["session_id"] for r in result["results"]]
        assert "s_night" in sids
        blob = json.dumps(result["results"], ensure_ascii=False).lower()
        assert "ibuprofen" in blob

    def test_cli_new_session_parent_discoverable_from_child(self, db, persistence):
        seed_session(db, "s_cli_old", "cli")
        seed_messages(db, "s_cli_old", {
            "role": "user",
            "content": "quartz lantern wiring diagram from yesterday",
        })
        db.sessions.end("s_cli_old", "new_session")
        seed_session(
            db,
            "s_cli_new",
            "cli",
            parent_session_id="s_cli_old",
        )
        result = json.loads(session_search(
            query="quartz lantern", db=db, persistence=persistence, current_session_id="s_cli_new",
        ))
        assert result["count"] >= 1
        assert "s_cli_old" in [r["session_id"] for r in result["results"]]


    def test_branched_parent_still_excluded(self, db, persistence):
        """/branch verbatim-copies the transcript into the child, so the
        parent's content IS the branch child's live context — it must not
        surface as a same-lineage recall hit (unlike /new-reset parents)."""
        seed_session(db, "s_p", "cli")
        seed_messages(db, "s_p", {
            "role": "user",
            "content": "zephyr crystal cache design",
        })
        db.sessions.end("s_p", "branched")
        seed_session(
            db,
            "s_q",
            "cli",
            parent_session_id="s_p",
            model_config={"_branched_from": "s_p"},
        )
        # /branch copies history into the child
        seed_messages(db, "s_q", {
            "role": "user",
            "content": "zephyr crystal cache design",
        })
        result = json.loads(session_search(
            query="zephyr crystal", db=db, persistence=persistence, current_session_id="s_q",
        ))
        sids = [r["session_id"] for r in result.get("results", [])]
        assert "s_p" not in sids

    def test_title_match_reset_parent_not_dropped(self, db, persistence):
        _seed_gateway_new_reset_chain(db)
        result = json.loads(session_search(
            query="Night ibuprofen plan", db=db, persistence=persistence, current_session_id="s_today",
        ))
        assert result["count"] >= 1
        sids = [r["session_id"] for r in result["results"]]
        assert "s_night" in sids

    def test_scroll_into_reset_parent_is_allowed(self, db, persistence):
        _seed_gateway_new_reset_chain(db)
        disc = json.loads(session_search(
            query="ibuprofen", db=db, persistence=persistence, current_session_id="s_today", limit=1,
        ))
        assert disc["count"] >= 1
        hit = disc["results"][0]
        scrolled = json.loads(session_search(
            session_id=hit["session_id"],
            around_message_id=hit["match_message_id"],
            db=db, persistence=persistence,
            current_session_id="s_today",
        ))
        assert scrolled["success"] is True
        assert scrolled["mode"] == "scroll"
        contents = " ".join(m.get("content") or "" for m in scrolled["messages"])
        assert "ibuprofen" in contents.lower()


class TestNewResetLineageBrowse:
    """Browse must list /new-reset conversations, not only cron/root rows."""

    def test_reset_parent_appears_in_browse(self, db, persistence):
        _seed_gateway_new_reset_chain(db)
        result = json.loads(session_search(db=db, persistence=persistence, current_session_id="s_today"))
        assert result["mode"] == "browse"
        sids = [r["session_id"] for r in result["results"]]
        assert "s_today" not in sids
        assert "s_night" in sids

    def test_browse_still_hides_live_delegation_child(self, db, persistence):
        seed_session(db, "s_main", "cli")
        seed_messages(db, "s_main", {"role": "user", "content": "parent work"})
        seed_session(
            db,
            "s_delegate",
            "cli",
            parent_session_id="s_main",
        )
        seed_messages(db, "s_delegate", {"role": "assistant", "content": "subagent work"})
        result = json.loads(session_search(db=db, persistence=persistence, current_session_id="s_other"))
        sids = [r["session_id"] for r in result["results"]]
        assert "s_delegate" not in sids
        assert "s_main" in sids

    def test_browse_lists_legacy_premarker_reset_child(self, db, persistence):
        """A pre-marker reset child (no _reset_from, admitted by the SQL
        same-key heuristic because its parent ended at a reset boundary on
        the same session_key) must not be re-hidden by a Python re-check.
        Regression guard for the follow-up to #85756."""
        seed_session(db, "s_old", "telegram", session_key="tg:legacy:1")
        seed_messages(db, "s_old", {"role": "user", "content": "legacy era chat"})
        db.sessions.end("s_old", "session_reset")
        # Legacy child: parent link + same session_key, NO _reset_from marker,
        # still live (end_reason=None).
        seed_session(
            db,
            "s_legacy_child",
            "telegram",
            parent_session_id="s_old",
            session_key="tg:legacy:1",
        )
        seed_messages(db, "s_legacy_child", {"role": "user", "content": "current era chat"})
        result = json.loads(session_search(db=db, persistence=persistence, current_session_id="s_other"))
        sids = [r["session_id"] for r in result["results"]]
        assert "s_legacy_child" in sids


def _unix(year, month, day):
    return int(datetime(year, month, day, tzinfo=UTC).timestamp())


def _set_started(db, **started_at_by_sid):
    for sid, ts in started_at_by_sid.items():
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET started_at = ? WHERE id = ?",
            (ts, sid),
        ))


class TestDiscoveryTemporalNarrowing:
    @pytest.mark.parametrize("value, expected", [
        ("24h", 86400), ("1d", 86400), ("2w", 2 * 604800), ("7D", 7 * 86400), (" 3 d ", 3 * 86400),
        ("2026-06-01", _unix(2026, 6, 1)), ("2026-06-01T12:00:00Z", _unix(2026, 6, 1) + 43200),
        (None, None), ("", None), ("7x", ValueError), ("not-a-date", ValueError),
    ])
    def test_parse_bound(self, value, expected):
        """Relative durations are now-minus-N (checked as an offset); ISO is absolute UTC."""
        from tools.session_search_tool import _parse_iso_bound
        if expected is ValueError:
            with pytest.raises(ValueError):
                _parse_iso_bound(value)
        elif isinstance(value, str) and value.strip() and value.strip()[-1].lower() in "hdw":
            assert abs((int(time.time()) - _parse_iso_bound(value)) - expected) < 5
        else:
            assert _parse_iso_bound(value) == expected

    def test_iso_window_is_applied_in_sql_not_as_a_post_filter(self, db, persistence, monkeypatch):
        """A June hit must survive even when FTS rank would fill the scan with August rows, so the
        bound has to live in the WHERE clause rather than trim the already-truncated top-N. An
        invalid bound is a tool error, not a silent unbounded search."""
        monkeypatch.setattr("tools.session_search_tool._DISCOVER_SCAN_LIMIT", 2)
        for i in range(4):
            sid = f"s_aug_{i}"
            seed_session(db, sid, "cli")
            seed_messages(db, sid, {"role": "user", "content": "modpack modpack modpack modpack"})
            seed_messages(db, sid, {"role": "assistant", "content": "modpack details " * 20})
            _set_started(db, **{sid: _unix(2026, 8, 10)})
        seed_session(db, "s_june", "cli")
        seed_messages(db, "s_june", {"role": "user", "content": "modpack"})
        seed_messages(db, "s_june", {"role": "assistant", "content": "ok"})
        _set_started(db, s_june=_unix(2026, 6, 15))

        result = json.loads(session_search(
            query="modpack", limit=5, after="2026-06-01", before="2026-07-01", db=db, persistence=persistence))
        assert result["success"] is True
        assert [r["session_id"] for r in result["results"]] == ["s_june"]
        assert json.loads(session_search(query="modpack", after="not-a-date", db=db, persistence=persistence))["success"] is False

    def test_relative_bounds_reach_the_tool_through_the_inline_executor(self, db, persistence):
        """after="7d" keeps the last week, before="7d" keeps everything older — and both must
        survive the production dispatch (INLINE_TOOL_EXECUTORS), which maps schema args to kwargs
        explicitly and used to drop the new parameters on the floor."""
        from types import SimpleNamespace

        from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext

        _seed_modpack_sessions(db)
        now = int(time.time())
        _set_started(db, s_newest=now - 2 * 86400, s_middle=now - 30 * 86400, s_oldest=now - 60 * 86400)
        agent = SimpleNamespace(_get_session_db_for_recall=lambda: db, persistence=persistence, session_id="current")
        ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1")

        def run(**args):
            out = json.loads(INLINE_TOOL_EXECUTORS["session_search"](
                agent, {"query": "modpack", "limit": 5, **args}, ctx))
            assert out["success"] is True
            return {r["session_id"] for r in out["results"]}

        assert run(after="7d") == {"s_newest"}
        assert run(before="7d") == {"s_middle", "s_oldest"}
        assert run(exclude_session_ids=["s_newest"]) == {"s_middle", "s_oldest"}


class TestDiscoverySessionExclusion:
    def test_exclude_session_ids_drops_whole_lineage(self, db, persistence):
        seed_session(db, "s_root", "cli")
        seed_messages(db, "s_root", {"role": "user", "content": "unique lineage token alpha"})
        seed_messages(db, "s_root", {"role": "assistant", "content": "noted unique lineage token alpha"})
        seed_session(db, "s_child", "cli", parent_session_id="s_root")
        seed_messages(db, "s_child", {"role": "user", "content": "follow-up unique lineage token alpha"})
        seed_messages(db, "s_child", {"role": "assistant", "content": "child unique lineage token alpha"})
        _set_started(db, s_root=_unix(2026, 6, 1), s_child=_unix(2026, 6, 2))

        found = json.loads(session_search(query="unique lineage token alpha", limit=5, db=db, persistence=persistence))
        assert {r["session_id"] for r in found["results"]} & {"s_root", "s_child"}
        excluded = json.loads(session_search(
            query="unique lineage token alpha", limit=5, exclude_session_ids=["s_child"], db=db, persistence=persistence))
        assert not {r["session_id"] for r in excluded["results"]} & {"s_root", "s_child"}


class TestBrowseDefaultLimit:
    def test_no_limit_browse_returns_ten_on_every_entry_point(self, db, tmp_path, monkeypatch):
        """Browse must not inherit discovery's default of 3 via the function, the registry
        handler, or the inline executor (the live path), each of which used to bake in 3."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))  # a call without a handle reads the home's store
        from types import SimpleNamespace

        from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
        from tools.registry import registry

        for i in range(12):
            seed_session(db, f"s_browse_{i:02d}", "cli")
            seed_messages(db, f"s_browse_{i:02d}", {"role": "user", "content": f"browse seed {i}"})
        agent = SimpleNamespace(_get_session_db_for_recall=lambda: db, session_id="current")
        ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1")

        for raw in (session_search(db=db), registry.get_entry("session_search").handler({}, db=db),
                    INLINE_TOOL_EXECUTORS["session_search"](agent, {}, ctx)):
            result = json.loads(raw)
            assert result["mode"] == "browse"
            assert len(result["results"]) == 10
        assert len(json.loads(session_search(db=db, limit=4))["results"]) == 4


class TestSameLineageHiddenDisclosure:
    """#103184: same-lineage hits dropped by the live-context skip must be
    disclosed in the payload instead of silently vanishing."""

    def test_unended_predecessor_hits_disclosed_not_silent(self, db, persistence):
        """A gateway predecessor whose end-write was lost (unended, same
        lineage) is still hidden, but the payload must say so instead of
        returning 0 results with no signal."""
        seed_session(db, "s_root", "telegram", session_key="tg:user:1", end_reason="session_reset")
        seed_session(
            db, "s_lost", "telegram",
            parent_session_id="s_root", session_key="tg:user:1",
            model_config={"_reset_from": "s_root"},
        )
        seed_messages(db, "s_lost", {"role": "user", "content": "published the zephyrwidgets repo link"})
        seed_session(
            db, "s_cur", "telegram",
            parent_session_id="s_lost", session_key="tg:user:1",
            model_config={"_reset_from": "s_lost"},
        )
        result = json.loads(session_search(
            query="zephyrwidgets", db=db, persistence=persistence, current_session_id="s_cur",
        ))
        assert result["success"] is True
        assert result["count"] == 0  # still hidden: unended == treated as live
        hidden = result["hidden_same_lineage"]
        assert hidden["count"] >= 1
        sessions = [s["session_id"] for s in hidden["sessions"]]
        assert "s_lost" in sessions
        lost = next(s for s in hidden["sessions"] if s["session_id"] == "s_lost")
        assert lost["end_reason"] is None  # the tell-tale of the lost end-write
        # The recovery the note recommends must work: a plain read of the disclosed id
        # (scroll rejects anchors in the current lineage, so the note must not suggest it).
        assert "around_message_id" not in hidden["note"]
        read = json.loads(session_search(session_id="s_lost", db=db, persistence=persistence, current_session_id="s_cur"))
        assert read["success"] is True and read["mode"] == "read"
        assert any("zephyrwidgets" in m["content"] for m in read["messages"])

    def test_current_session_live_rows_not_disclosed_as_hidden(self, db, persistence):
        """The current session's own live rows are already in context —
        skipping them is expected and must NOT light up hidden_same_lineage."""
        seed_session(db, "s_root", "telegram", session_key="tg:user:1", end_reason="session_reset")
        seed_session(
            db, "s_cur", "telegram",
            parent_session_id="s_root", session_key="tg:user:1",
            model_config={"_reset_from": "s_root"},
        )
        seed_messages(db, "s_cur", {"role": "user", "content": "zephyrwidgets note to self"})
        result = json.loads(session_search(
            query="zephyrwidgets", db=db, persistence=persistence, current_session_id="s_cur",
        ))
        assert result["count"] == 0
        assert "hidden_same_lineage" not in result

    def test_ended_predecessor_surfaces_without_disclosure(self, db, persistence):
        """The normal /new path (ended predecessor) keeps returning results and
        never grows a hidden_same_lineage note."""
        _seed_gateway_new_reset_chain(db)
        result = json.loads(session_search(
            query="ibuprofen", db=db, persistence=persistence, current_session_id="s_today",
        ))
        assert result["count"] >= 1
        assert "hidden_same_lineage" not in result


class TestDiscoveryMetadataFromMatchedSession:
    """#103184: when/title must describe the matched conversation, not the
    (possibly months older) lineage root of a long-lived gateway chain."""

    def _age_the_root(self, db):
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET started_at = ?, title = ? WHERE id = ?",
            (1754956800, "MCP root servers", "s_aug12"),
        ))

    def test_fts_hit_metadata_from_matching_session(self, db, persistence):
        _seed_gateway_new_reset_chain(db)
        self._age_the_root(db)
        result = json.loads(session_search(
            query="ibuprofen", db=db, persistence=persistence, current_session_id="s_today",
        ))
        hit = next(r for r in result["results"] if r["session_id"] == "s_night")
        assert hit["title"] == "Night ibuprofen plan"
        assert "2025" not in hit["when"]  # not the root's August-2025 started_at
        assert hit["parent_session_id"] == "s_aug12"  # lineage still exposed

    def test_title_match_metadata_from_matched_session(self, db, persistence):
        _seed_gateway_new_reset_chain(db)
        self._age_the_root(db)
        result = json.loads(session_search(
            query="Night ibuprofen plan", db=db, persistence=persistence, current_session_id="s_today",
        ))
        assert result["count"] >= 1
        hit = next(r for r in result["results"] if r["session_id"] == "s_night")
        assert hit["title"] == "Night ibuprofen plan"
        assert "2025" not in hit["when"]

# =========================================================================
# Search inside one session: query + session_id (the compaction recovery shape)
# =========================================================================

def _compact(db, sid, *replacement):
    db.messages.compact(sid, [NewMessage.from_live(m) for m in replacement or (
        {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] summary"},
        {"role": "assistant", "content": "Continuing."})])


class TestSearchWithinSession:
    """``query`` + ``session_id`` searches that session's compression lineage
    instead of silently reading the whole session (the recovery footer the
    context compressor writes uses exactly this shape)."""

    def test_query_with_session_id_returns_matches_not_a_read(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="NeoForge", session_id="s_oldest", persistence=persistence))
        assert result["success"] is True
        assert result["mode"] == "discover"
        assert result["session_id"] == "s_oldest"
        assert result["count"] >= 1
        assert {r["session_id"] for r in result["results"]} == {"s_oldest"}
        assert all("NeoForge" in r["snippet"] for r in result["results"])

    def test_scope_excludes_other_sessions_with_the_same_terms(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="modpack", session_id="s_middle", limit=10, persistence=persistence))
        assert result["count"] >= 2  # one result per matching message, not per session
        assert {r["session_id"] for r in result["results"]} == {"s_middle"}
        ids = [r["match_message_id"] for r in result["results"]]
        assert len(ids) == len(set(ids))

    def test_match_ids_feed_the_scroll_shape(self, db, persistence):
        _seed_modpack_sessions(db)
        hit = json.loads(session_search(query="NeoForge", session_id="s_oldest", persistence=persistence))["results"][0]
        scrolled = json.loads(session_search(
            session_id=hit["session_id"], around_message_id=hit["match_message_id"], persistence=persistence))
        assert scrolled["mode"] == "scroll"
        assert hit["match_message_id"] in [m["id"] for m in scrolled["messages"]]

    def test_no_match_inside_session_is_empty_not_a_read(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="alternator", session_id="s_oldest", persistence=persistence))
        assert result["mode"] == "discover"
        assert result["count"] == 0
        assert "messages" not in result

    @pytest.mark.parametrize("sort,expected", [("newest", ["tool", "assistant", "user"]),
                                               ("oldest", ["user", "assistant", "tool"])])
    def test_mixed_role_date_sorts_merge_by_timestamp(self, db, persistence, sort, expected):
        seed_session(db, "s_mixed", "cli")
        seed_messages(db, "s_mixed",
                      {"role": "user", "content": "ORDERMARK first", "timestamp": 1_000.0},
                      {"role": "assistant", "content": "ORDERMARK second", "timestamp": 2_000.0},
                      {"role": "tool", "content": "ORDERMARK third", "tool_call_id": "c1", "tool_name": "terminal",
                       "timestamp": 3_000.0})
        for limit in (1, 3):
            result = json.loads(session_search(query="ORDERMARK", session_id="s_mixed", sort=sort, limit=limit,
                                               role_filter="user,assistant,tool", persistence=persistence))
            assert [r["matched_role"] for r in result["results"]] == expected[:limit], result
        # Discovery across sessions keeps one hit per session: the date-first one.
        found = json.loads(session_search(query="ORDERMARK", sort=sort, limit=1, role_filter="user,assistant,tool",
                                          persistence=persistence))
        assert [r["matched_role"] for r in found["results"]] == expected[:1], found

    def test_unknown_session_id_is_an_error(self, db, persistence):
        _seed_modpack_sessions(db)
        result = json.loads(session_search(query="modpack", session_id="s_missing", persistence=persistence))
        assert result["success"] is False
        assert "s_missing" in result["error"]

    def test_in_place_compacted_rows_of_current_session(self, db, persistence):
        """Footer shape: the session's own archived rows are found; its live rows
        (already in context) are not, and each returned id scrolls."""
        seed_session(db, "s_cur", "cli")
        seed_messages(db, "s_cur", {"role": "user", "content": "the basalt relay token is zq-4471"},
                      {"role": "assistant", "content": "Stored the basalt relay token."})
        _compact(db, "s_cur")
        seed_messages(db, "s_cur", {"role": "user", "content": "basalt relay is live again"})
        seed_session(db, "s_other", "cli")
        seed_messages(db, "s_other", {"role": "user", "content": "unrelated basalt relay chatter"})

        result = json.loads(session_search(
            query="basalt relay", session_id="s_cur", current_session_id="s_cur", limit=10, persistence=persistence))
        assert result["success"] is True
        contents = [m["content"] for r in result["results"] for m in r["messages"]
                    if m["id"] == r["match_message_id"]]
        assert any("zq-4471" in c for c in contents)
        assert not any("live again" in c for c in contents)
        assert {r["session_id"] for r in result["results"]} == {"s_cur"}
        for r in result["results"]:
            scrolled = json.loads(session_search(
                session_id=r["session_id"], around_message_id=r["match_message_id"],
                current_session_id="s_cur", persistence=persistence))
            assert scrolled["mode"] == "scroll", scrolled

    def test_compression_lineage_is_searched_from_the_tip(self, db, persistence):
        seed_session(db, "s_root", "cli")
        seed_messages(db, "s_root", {"role": "user", "content": "pin the cobalt manifest at v9"},
                      {"role": "assistant", "content": "cobalt manifest pinned at v9"})
        db.sessions.end("s_root", "compression")
        seed_session(db, "s_tip", "cli", parent_session_id="s_root")
        seed_messages(db, "s_tip", {"role": "user", "content": "carry on"})

        result = json.loads(session_search(
            query="cobalt manifest", session_id="s_tip", current_session_id="s_tip", persistence=persistence))
        assert result["count"] >= 1
        assert {r["session_id"] for r in result["results"]} == {"s_root"}

    def test_scope_is_applied_in_sql_so_outside_hits_cannot_fill_the_limit(self, db, persistence):
        seed_session(db, "s_target", "cli")
        seed_messages(db, "s_target", {"role": "user", "content": "saffron kernel flag"})
        for i in range(400):
            seed_session(db, f"s_noise{i}", "cli")
            seed_messages(db, f"s_noise{i}", {"role": "user", "content": "saffron kernel flag saffron kernel flag"})
        hits = persistence.search.search_messages("saffron kernel", limit=5, session_ids=["s_target"])
        assert [h.session_id for h in hits] == ["s_target"]
        result = json.loads(session_search(query="saffron kernel", session_id="s_target", persistence=persistence))
        assert result["count"] == 1


def _stored_call(name, arguments):
    return {"id": "c1", "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments)}}


class TestOwnEchoRetryEdges:
    """Edges of the own-echo filter and its any-term retry."""

    @pytest.mark.parametrize("bad_name", [["session_search"], {"name": "session_search"}])
    def test_malformed_bridge_name_is_history_not_a_crash(self, db, persistence, bad_name):
        # A stored tool_call whose nested name is not a string is not a valid invocation,
        # but it is valid JSON; the echo classifier must treat it as history, not raise.
        seed_session(db, "s_bad", "cli")
        seed_messages(db, "s_bad", {"role": "assistant", "content": "", "tool_calls": [
            _stored_call("tool_call", {"calls": [{"name": bad_name, "arguments": {"query": "xrneedle"}}]})]})
        db.sessions.end("s_bad", "user_exit")
        result = json.loads(session_search(query="xrneedle", db=db, persistence=persistence))
        assert result["success"] is True, result
        assert [r["session_id"] for r in result["results"]] == ["s_bad"], result

    def test_malformed_outer_name_is_history_not_a_crash(self, db, persistence):
        seed_session(db, "s_bad", "cli")
        seed_messages(db, "s_bad", {"role": "assistant", "content": "", "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": ["session_search"],
                                                          "arguments": json.dumps({"query": "xrneedle"})}}]})
        db.sessions.end("s_bad", "user_exit")
        result = json.loads(session_search(query="xrneedle", db=db, persistence=persistence))
        assert result["success"] is True, result

    @pytest.mark.parametrize("separator", [",", "%"])
    def test_comma_separated_terms_relax_after_own_echo(self, db, persistence, separator):
        # The store turns ',' and '%' into whitespace (implicit AND), so the retry must see two
        # units: it is the store's own rewrite (any_term_query), not a second parser in the tool.
        seed_session(db, "s_past", "cli")
        seed_messages(db, "s_past", {"role": "assistant", "content": "xrneoforge"})
        db.sessions.end("s_past", "user_exit")
        seed_session(db, "s_live", "cli")
        seed_messages(db, "s_live", {"role": "user", "content": "xrneoforge xrspawning"})
        query = f"xrneoforge{separator}xrspawning"
        result = json.loads(session_search(query=query, db=db, persistence=persistence, current_session_id="s_live"))
        assert result.get("relaxed_from") == query, result
        assert [r["session_id"] for r in result["results"]] == ["s_past"], result

    def test_hidden_predecessor_recall_only_row_does_not_block_retry(self, db, persistence):
        # An unended same-lineage predecessor that only *searched* holds no evidence: it must
        # not be disclosed as hidden history nor block the any-term retry.
        query = "xrneoforge xrspawning"
        seed_session(db, "s_past", "cli")
        seed_messages(db, "s_past", {"role": "assistant", "content": "xrneoforge"})
        db.sessions.end("s_past", "user_exit")
        seed_session(db, "s_root", "telegram", session_key="tg:user:1", end_reason="session_reset")
        seed_session(db, "s_lost", "telegram", parent_session_id="s_root", session_key="tg:user:1",
                     model_config={"_reset_from": "s_root"})
        seed_messages(db, "s_lost", {"role": "assistant", "content": "", "tool_calls": [
            _stored_call("session_search", {"query": query})]})
        seed_session(db, "s_cur", "telegram", parent_session_id="s_lost", session_key="tg:user:1",
                     model_config={"_reset_from": "s_lost"})
        result = json.loads(session_search(query=query, db=db, persistence=persistence, current_session_id="s_cur"))
        assert [r["session_id"] for r in result["results"]] == ["s_past"], result
        assert "hidden_same_lineage" not in result, result

# =========================================================================
# display_metadata emit — read-path for per-message attribution
# =========================================================================

class TestDisplayMetadataEmit:
    """`_shape_message` must surface stored per-message attribution.

    The persist path (agent/turn_context.py) writes ``display_metadata`` onto
    every user message when pre_llm_call metadata is available. Without the
    emit below, session_search returns the words but not who/where — the
    attribution blindness post-compaction. Complements PR #96081 (write path).
    """

    def _row(self, **kw):
        """Attribute-style row mirroring the dataclass contract upstream's
        _shape_message now expects (every field present, optional ones None)."""
        base = {"id": 0, "role": "user", "content": "", "timestamp": "t",
                "tool_name": None, "tool_calls": None, "tool_call_id": None,
                "display_metadata": None}
        base.update(kw)
        return SimpleNamespace(**base)

    def test_emits_dict_metadata_when_present(self):
        meta = {
            "platform": "telegram",
            "chat_id": "-1001234567890",
            "chat_type": "group",
            "user_id": "555000111",
            "user_name": "synthetic_user",
            "chat_name": "Synthetic Room",
            "origin": "text",
        }
        row = self._row(id=1, content="hello", display_metadata=meta)
        shaped = _shape_message(row)
        assert shaped["display_metadata"] == meta
        # Core shape unchanged
        assert shaped["id"] == 1
        assert shaped["role"] == "user"
        assert shaped["content"] == "hello"

    def test_omits_metadata_when_absent(self):
        row = self._row(id=3, role="assistant", content="reply")
        shaped = _shape_message(row)
        assert "display_metadata" not in shaped

    def test_search_round_trips_metadata_in_result(self, db, persistence):
        seed_session(db, "s_meta", "telegram")
        meta = {
            "platform": "telegram",
            "chat_id": "-100999888777",
            "chat_type": "group",
            "user_id": "777666555",
            "user_name": "synthetic_user",
            "chat_name": "Synthetic Room",
            "origin": "text",
        }
        seed_messages(db, "s_meta", {
            "role": "user", "content": "attributed needle", "display_metadata": meta,
        })
        result = json.loads(session_search(query="attributed", db=db, persistence=persistence, limit=1))
        assert result["success"] is True
        assert result["results"]
        hit = result["results"][0]
        # Discovery wraps messages in bookend/messages; find the attributed one.
        found = False
        for m in hit.get("messages", []):
            if m.get("content") == "attributed needle":
                assert m.get("display_metadata") == meta
                found = True
        assert found, "attributed message not present in discovery output"

    def test_sealed_keys_never_emit(self):
        """Sealed text in ``display_metadata`` must not leave ``_shape_message``.

        ``withheld_prompt`` is what the user typed on a turn a ``pre_llm_call``
        hook vetoed — the store keeps it in metadata precisely so model-facing
        readers only ever see the placeholder row content (session_rules/turns.py).
        ``typed_ask`` is the sibling sealed key. Recall output is model-facing, so
        both drop while the attribution keys ride along untouched.
        """
        meta = {
            "platform": "telegram",
            "chat_id": "-1001234567890",
            "chat_type": "group",
            "user_id": "555000111",
            "user_name": "synthetic_user",
            "chat_name": "Synthetic Room",
            "origin": "text",
            "withheld_prompt": "synthetic vetoed ask body",
            "typed_ask": "synthetic typed ask body",
        }
        row = self._row(id=2, content="[Message withheld]", display_metadata=meta)
        shaped = _shape_message(row)
        emitted = shaped["display_metadata"]
        assert "withheld_prompt" not in emitted
        assert "typed_ask" not in emitted
        assert emitted["platform"] == "telegram"
        assert emitted["chat_id"] == "-1001234567890"
        assert emitted["chat_type"] == "group"
        assert emitted["user_name"] == "synthetic_user"
        assert emitted["chat_name"] == "Synthetic Room"
        assert emitted["origin"] == "text"

    def test_search_withholds_sealed_keys_and_redacts_the_rest(self, db, persistence):
        """A stored row's sealed text never reaches search output, and the keys
        that do emit get the same strict redaction as content/tool_calls."""
        secret = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"  # split: push protection
        withheld = "synthetic vetoed ask never to be surfaced"
        typed_ask = "synthetic typed ask never to be surfaced"
        seed_session(db, "s_sealed", "telegram")
        meta = {
            "platform": "telegram",
            "chat_id": "-100999888777",
            "chat_type": "group",
            "user_id": "777666555",
            "user_name": "synthetic_user",
            "chat_name": "Synthetic Room",
            "origin": "text",
            "withheld_prompt": withheld,
            "typed_ask": typed_ask,
            "reply_to": f"deploy token {secret}",
        }
        seed_messages(db, "s_sealed", {
            "role": "user",
            "content": "sealedneedle [Message withheld: a pre_llm_call policy hook blocked it.]",
            "display_metadata": meta,
        })
        raw = session_search(query="sealedneedle", db=db, persistence=persistence, limit=1)
        result = json.loads(raw)
        assert result["success"] is True
        assert result["results"]
        # Neither the vetoed text nor the typed ask may appear anywhere in output.
        assert withheld not in raw
        assert typed_ask not in raw
        assert "withheld_prompt" not in raw
        assert "typed_ask" not in raw
        # The redaction-tripping value in a non-sealed key is scrubbed.
        assert secret not in raw
        hit = result["results"][0]
        emitted = next(
            m["display_metadata"] for m in hit.get("messages", [])
            if (m.get("display_metadata") or {}).get("chat_id") == "-100999888777"
        )
        assert emitted["platform"] == "telegram"
        assert emitted["chat_id"] == "-100999888777"
        assert emitted["chat_type"] == "group"
        assert emitted["user_id"] == "777666555"
        assert emitted["user_name"] == "synthetic_user"
        assert emitted["chat_name"] == "Synthetic Room"
        assert emitted["origin"] == "text"
        assert "reply_to" in emitted and secret not in emitted["reply_to"]


# =========================================================================
# provenance label — a user-role row is not always a person
# =========================================================================

class TestProvenanceLabel:
    """``role="user"`` is shared by people and producer notices (a delegation
    completion, a process completion, an internal notification). ``_shape_message``
    labels which one a row is, from the row's declared presentation or its
    ``display_kind`` column — so a search never hands a notice back as if a person
    had said it."""

    def _row(self, **kw):
        base = {"id": 0, "role": "user", "content": "", "timestamp": "t",
                "tool_name": None, "tool_calls": None, "tool_call_id": None,
                "display_metadata": None, "display_kind": None}
        base.update(kw)
        return SimpleNamespace(**base)

    def test_declared_person_is_user(self):
        row = self._row(display_metadata={"presentation": "user"})
        assert _shape_message(row)["provenance"] == "user"

    def test_display_kind_only_notice_is_not_a_person(self):
        """The case a presentation-only emit misses: a producer stamps
        ``display_kind`` and no ``presentation`` (async_delegation_complete)."""
        row = self._row(display_kind="async_delegation_complete")
        shaped = _shape_message(row)
        assert shaped["provenance"] == "notice"
        assert "display_metadata" not in shaped  # nothing was declared

    def test_declared_notice_is_notice(self):
        row = self._row(display_metadata={"presentation": "notice"})
        assert _shape_message(row)["provenance"] == "notice"

    def test_undeclared_row_is_legacy(self):
        assert _shape_message(self._row(content="olive"))["provenance"] == "legacy"

    def test_assistant_and_tool_rows_carry_no_provenance(self):
        for role in ("assistant", "tool"):
            assert "provenance" not in _shape_message(self._row(role=role))

    def test_search_labels_a_delegation_completion_notice(self, db, persistence):
        """Round-trip: a stored async-delegation completion comes back marked
        ``notice`` while the prompt beside it is marked ``user``."""
        seed_session(db, "s_notice", "telegram")
        seed_messages(db, "s_notice", {
            "role": "user", "content": "notice needle human prompt",
            "display_metadata": {"presentation": "user"},
        }, {
            "role": "user",
            "content": "notice needle [ASYNC DELEGATION COMPLETE] subagent result",
            "display_kind": "async_delegation_complete",
        })
        result = json.loads(session_search(query="notice needle", db=db, persistence=persistence, limit=1))
        assert result["success"] is True
        hit = result["results"][0]
        prompts = [m for m in hit.get("messages", []) if m["role"] == "user"]
        assert any(m.get("provenance") == "notice" for m in prompts), hit
        assert any(m.get("provenance") == "user" for m in prompts), hit
