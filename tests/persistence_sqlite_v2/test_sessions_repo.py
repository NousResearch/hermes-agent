"""The sqlite-v2 sessions and lineage repositories: behaviour on the canonical schema, their statement budgets and
their statement registration.

Transcripts are seeded as canonical rows (a ``message`` entry and its text part) on the store's own writer, so these
cases run whatever state the messages repository is in; every verb under test runs through the store handle.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any, Optional

import pytest

from persistence import AuthorityRefusal, RetiredSessionError, SessionId, SessionWriteGuarded
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationMessage, NewMessage, TranscriptView
from persistence.conversation.sessions import (
    CANONICAL_BOT_CHAT_TITLE, SKILL_SCAFFOLD_PREFIX, SESSION_ROW_COLUMNS, CanonicalTitleLocked, NewSession, ReplaceSessionConfig,
    RecentBrowseQuery, SessionCountQuery, SessionExists, SessionLineageKind, SessionOrder, SessionQuery, SessionRecord, SessionWindow,
    TitleConflict, TitleSource,
)
from persistence.sqlite.conversation._store.compression import _CONVERSATION_MODEL_CONFIG_KEYS
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation import _session_handoff, _session_rows
from persistence.sqlite_v2.conversation.lineage import _CONVERSATION_KEYS
from persistence.sqlite_v2.housekeeping import delete_engine
# The store fixture and the statement trace come with the budget helpers.
from tests.persistence_sqlite_v2.test_stmt_budgets import (
    _traced_connections, assert_independent_of_n, assert_within, measuring, store,
)
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text
from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY as REJECTED

# The typed receipt columns a raw-SQL seed fills from its body (P2 A2).
TYPED = ", ".join(RECEIPT_TYPED)
TYPED_SLOTS = ", ".join("?" * len(RECEIPT_TYPED))
TYPED_SET = ", ".join(f"{c} = ?" for c in RECEIPT_TYPED)

OWN_MODULES = {f"persistence.sqlite_v2.conversation.{m}" for m in (
    "sessions", "lineage", "_session_rows", "_session_writes", "_session_graph", "_session_listing", "_session_handoff")}


def sid(value: str) -> SessionId:
    return SessionId(value)


def new(session_id: str, source: str = "cli", **fields: Any) -> NewSession:
    return NewSession(sid(session_id), source, **fields)


def add_messages(store: Any, session_id: str, *rows: tuple[str, str], at: Optional[float] = None) -> list[int]:
    """Canonical transcript rows (a message entry plus its content part) for ``session_id``; returns their ids."""
    def write(conn: Any) -> list[int]:
        ids = []
        for role, text in rows:
            (mid,) = conn.execute(
                "INSERT INTO messages(session_id, seq, kind, role, created_at) "
                "SELECT ?1, COALESCE(MAX(seq), 0) + 1, 'message', ?2, ?3 FROM messages WHERE session_id = ?1 "
                "RETURNING id", (session_id, role, time.time() if at is None else at)).fetchone()
            conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 4, 'text', 'plain', ?)",
                         (mid, text))
            ids.append(int(mid))
        return ids
    return store.holder().write(write)


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    with store.holder().read() as conn:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]


# ------------------------------------------------------------------ rows and records


def test_create_then_get_reads_every_home_of_the_row(store: Any):
    s = store.sessions
    s.create(new("a", model="m1", cwd="/w/a", git_repo_root="/w", model_config={"k": 1}, system_prompt="sys",
                 session_key="agent:main:telegram:dm:1", chat_id="c1", chat_type="dm", user_id="u1",
                 display_name="Ann", origin={"platform": "telegram"}, transport_profile="tp"))
    record = s.get(sid("a"))
    assert record is not None and isinstance(record, SessionRecord)
    assert (record.source, record.created_source, record.model, record.cwd, record.git_repo_root) == \
        ("cli", "cli", "m1", "/w/a", "/w")
    assert dict(record.model_config) == {"k": 1} and record.model_config_json == json.dumps({"k": 1})
    assert record.system_prompt == "sys" and record.system_prompt_hash is not None
    assert (record.session_key, record.chat_id, record.chat_type, record.user_id, record.display_name) == \
        ("agent:main:telegram:dm:1", "c1", "dm", "u1", "Ann")
    assert record.origin == {"platform": "telegram"} and record.transport_profile == "tp"
    assert record.ended_at is None and record.parent_session_id is None
    assert record.lineage_kind is SessionLineageKind.NONE
    assert (record.message_count, record.input_tokens, record.git_metadata_generation) == (0, 0, 0)
    assert tuple(record.as_session_row())[: len(SESSION_ROW_COLUMNS)] == SESSION_ROW_COLUMNS
    assert s.get(sid("missing")) is None


def test_record_digests_are_hashed_from_the_row_on_access_with_no_cache(store: Any):
    """V2C-F08 (Option B): a record's prompt and tools hashes are the SHA-256 of the texts its own row holds, computed
    when read; the provider keeps no digest cache between records."""
    def direct(text: Optional[str]) -> Optional[str]:
        return None if text is None else hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()

    assert not hasattr(_session_rows, "_DigestCache") and not hasattr(_session_rows, "_DIGESTS")
    assert not hasattr(_session_rows, "prefix_digests")
    s = store.sessions
    s.create(new("pa", system_prompt="sys prompt", model_config={"k": 1}))
    s.update_tool_pin(sid("pa"), [{"name": "terminal"}])
    record = s.get(sid("pa"))
    listed = s.list_sessions(SessionQuery(), SessionWindow(limit=5))[0].session
    (tools_text,) = raw(store, "SELECT t.tools_json FROM messages m CROSS JOIN prefixes x "
                               "ON x.sha256 = m.prefix_sha256 "
                               "CROSS JOIN prefix_tools t ON t.sha256 = x.tools_sha256 "
                               "WHERE m.session_id = 'pa' AND m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1")[0]
    assert record.system_prompt_hash == direct("sys prompt") == listed.system_prompt_hash
    assert tools_text is not None and listed.tool_names == direct(tools_text) and record.tool_names == tools_text
    assert record.tool_pin == [{"name": "terminal"}] and listed.tool_pin is None
    s.create(new("pb"))
    bare = s.get(sid("pb"))
    assert bare.system_prompt_hash is None and bare.tool_pin is None


def test_create_keeps_what_an_earlier_writer_set_and_fills_the_rest(store: Any):
    s = store.sessions
    s.create(new("k", source="unknown", model="first"))
    s.create(new("k", source="telegram", model="second", cwd="/w/k", chat_id="c9"))
    record = s.get(sid("k"))
    assert (record.source, record.model, record.cwd, record.chat_id) == ("telegram", "first", "/w/k", "c9")


def test_a_child_inherits_its_parents_workspace_and_project_but_not_a_reset_childs(store: Any):
    s = store.sessions
    s.create(new("p", cwd="/w/p", git_repo_root="/w"))
    store.holder().write(lambda c: c.execute(
        "INSERT INTO session_views(principal_id, session_id, project_id, updated_at) "
        "SELECT owner_principal_id, id, 'proj-1', 0 FROM sessions WHERE id = 'p'"))
    s.create(new("branch", parent_session_id=sid("p"), lineage_kind=SessionLineageKind.BRANCH))
    s.create(new("reset", parent_session_id=sid("p"), lineage_kind=SessionLineageKind.RESET))
    branch, reset = s.get(sid("branch")), s.get(sid("reset"))
    assert (branch.cwd, branch.git_repo_root, branch.parent_session_id) == ("/w/p", "/w", "p")
    assert branch.branched_from == "p" and branch.lineage_kind is SessionLineageKind.BRANCH
    assert branch.project_id == "proj-1" and reset.project_id is None
    assert raw(store, "SELECT kind FROM links WHERE session_id = 'reset'") == [("reset",)]


def test_a_deleted_id_is_never_creatable_again(store: Any):
    store.holder().write(lambda c: c.execute(
        "INSERT INTO receipts(key, kind, session_id, created_at) VALUES ('retired_session:gone', 'retired_session', "
        "'gone', 0)"))
    with pytest.raises(RetiredSessionError):
        store.sessions.create(new("gone"))
    with pytest.raises(RetiredSessionError):
        store.sessions.create_exclusive(sid("gone"), source="api")


def test_create_exclusive_inserts_once(store: Any):
    s = store.sessions
    record = s.create_exclusive(sid("x"), source="api", model="m", title="  Hello\u200b  world ")
    assert (record.title, record.title_source, record.created_source, record.profile_name) == \
        ("Hello world", None, None, None)
    with pytest.raises(SessionExists):
        s.create_exclusive(sid("x"), source="api")


def test_lazy_totals_load_on_first_access_after_the_usage_buffer_drains(store: Any):
    s = store.sessions
    s.create(new("t"))
    add_messages(store, "t", ("user", "hi"), ("assistant", "hello"))
    store.holder().usage_buffer.enqueue({"session_id": "t", "at": time.time(), "input_tokens": 7, "output_tokens": 3})
    record = s.get(sid("t"))
    assert (record.message_count, record.input_tokens, record.output_tokens, record.api_call_count) == (2, 7, 3, 1)
    assert store.holder().usage_buffer.pending() == 0
    plain = SessionRecord(**{f.name: getattr(record, f.name) for f in dataclasses.fields(SessionRecord)})
    assert plain == record and record == plain                       # a lazy record equals the plain one


# ------------------------------------------------------------------ lifecycle, titles, config, flags


def test_end_is_first_wins_and_a_reset_reason_advances_the_peer(store: Any):
    s = store.sessions
    s.create(new("e", source="telegram", session_key="agent:main:telegram:dm:7"))
    s.end(sid("e"), "session_reset")
    s.end(sid("e"), "compression")
    assert s.get(sid("e")).end_reason == "session_reset"
    assert raw(store, "SELECT generation FROM peer_boundaries") == [(1,)]
    assert s.promote_to_reset(sid("e")) is False
    s.reopen(sid("e"))
    assert s.get(sid("e")).ended_at is None


def test_titles_yield_only_to_the_rules(store: Any):
    s = store.sessions
    s.create(new("t1"))
    s.create(new("t2"))
    assert s.set_title(sid("t1"), "Plan")
    with pytest.raises(TitleConflict):
        s.set_title(sid("t2"), "Plan")
    assert s.set_auto_title(sid("t2"), "Auto", source=TitleSource.DERIVED)
    assert s.set_auto_title(sid("t2"), "Better", source=TitleSource.LLM)
    assert not s.set_auto_title(sid("t2"), "Worse", source=TitleSource.DERIVED)
    assert (s.get_title(sid("t2")), s.get_title_source(sid("t2"))) == ("Better", TitleSource.LLM)
    s.end(sid("t1"), "compression")
    s.create(new("t1-next", parent_session_id=sid("t1")))
    assert s.set_title(sid("t1-next"), "Plan")                   # a compression ancestor hands its title on
    assert s.get_title(sid("t1")) is None and s.title_holder("Plan", excluding=sid("x")) == "t1-next"
    assert s.next_title_in_lineage("Plan") == "Plan #2"
    s.create(new("bot"))
    s.set_title(sid("bot"), CANONICAL_BOT_CHAT_TITLE)
    s.set_hidden(sid("bot"), True)
    with pytest.raises(CanonicalTitleLocked):
        s.set_title(sid("bot"), "Renamed")


def test_config_writes_append_prefix_entries_and_keep_the_fork_point(store: Any):
    s = store.sessions
    s.create(new("cfg"))
    s.patch_model_config(sid("cfg"), {"_fork_after_row_id": 12, "a": 1})
    s.replace_session_config(sid("cfg"), ReplaceSessionConfig({"b": 2}, model="m2"))
    record = s.get(sid("cfg"))
    assert dict(record.model_config) == {"b": 2, "_fork_after_row_id": 12} and record.fork_after_row_id == 12
    assert record.model == "m2"
    s.patch_model_config(sid("cfg"), {"_fork_after_row_id": None})
    assert "_fork_after_row_id" not in s.get(sid("cfg")).model_config
    entries = raw(store, "SELECT COUNT(*) FROM messages WHERE session_id = 'cfg' AND kind = 'prefix'")[0][0]
    assert entries >= 3


def test_a_branch_child_starts_with_the_parents_rejected_thinking(store: Any):
    """A branch replays the parent's copied transcript, so the signed thinking the parent retired stays retired; reset,
    delegate and plain children copy no transcript and start with none (main 1b8559415c)."""
    s = store.sessions
    s.create(new("par"))
    s.patch_model_config(sid("par"), {REJECTED: ["fp-a", "fp-b"], "other": 1})
    s.create(new("br", parent_session_id=sid("par"), lineage_kind=SessionLineageKind.BRANCH))
    s.create(new("mk", parent_session_id=sid("par"), model_config={"max_iterations": 3, "_branched_from": "par"}))
    assert s.get(sid("br")).model_config == {REJECTED: ["fp-a", "fp-b"], "_branched_from": "par"}
    assert s.get(sid("mk")).model_config == {REJECTED: ["fp-a", "fp-b"], "max_iterations": 3, "_branched_from": "par"}
    for kind in (SessionLineageKind.RESET, SessionLineageKind.DELEGATE, SessionLineageKind.NONE):
        s.create(new(f"kid-{kind.value}", parent_session_id=sid("par"), lineage_kind=kind))
        assert REJECTED not in s.get(sid(f"kid-{kind.value}")).model_config
    # A copy taken once: neither side's later write reaches the other, nor does creating the child again.
    s.patch_model_config(sid("br"), {REJECTED: ["fp-a", "fp-b", "fp-c"]})
    assert s.get_model_config_value(sid("par"), REJECTED) == ["fp-a", "fp-b"]
    s.patch_model_config(sid("par"), {REJECTED: ["fp-d"]})
    s.create(new("br", parent_session_id=sid("par"), lineage_kind=SessionLineageKind.BRANCH))
    assert s.get_model_config_value(sid("br"), REJECTED) == ["fp-a", "fp-b", "fp-c"]


def test_patch_at_tip_writes_the_live_continuation(store: Any):
    s = store.sessions
    s.create(new("root"))
    s.patch_model_config(sid("root"), {"_fork_after_row_id": 4})
    s.end(sid("root"), "compression")
    s.create(new("tip", parent_session_id=sid("root")))
    assert s.patch_model_config_at_tip(sid("root"), {"flag": True}) == "tip"
    assert s.get(sid("tip")).model_config.get("flag") is True and "flag" not in s.get(sid("root")).model_config
    assert s.recent_model_config_key_ids("_fork_after_row_id", 5) == ()           # a compressed root is not live
    s.patch_model_config(sid("tip"), {"_fork_after_row_id": 9})
    assert s.recent_model_config_key_ids("_fork_after_row_id", 5) == ("tip",)


def test_workspace_claims_count_generations_and_fence_git_metadata(store: Any):
    s = store.sessions
    s.create(new("w"))
    first = s.update_cwd(sid("w"), "/w/one", "main", "/w")
    second = s.update_cwd(sid("w"), "/w/two")
    assert (first, second) == (1, 2) and s.get(sid("w")).git_metadata_generation == 2
    assert not s.publish_git_metadata(sid("w"), "/w/two", first, git_branch="old")
    assert s.publish_git_metadata(sid("w"), "/w/two", second, git_branch="dev")
    assert s.get(sid("w")).git_branch == "dev"


def test_flags_cover_the_compression_lineage_only(store: Any):
    s = store.sessions
    s.create(new("l1"))
    s.end(sid("l1"), "compression")
    s.create(new("l2", parent_session_id=sid("l1")))
    s.create(new("fork", parent_session_id=sid("l2"), lineage_kind=SessionLineageKind.BRANCH))
    assert s.set_pinned(sid("l2"), True)
    assert (s.get(sid("l1")).pinned, s.get(sid("l2")).pinned, s.get(sid("fork")).pinned) == (True, True, False)
    change = s.set_archived(sid("l1"), True)
    assert change.changed and set(change.archived_ids) == {"l1", "l2"}
    assert s.unarchive_recoverable(sid("l1")) is False                       # the tip ended for no recoverable reason
    assert s.set_read(sid("l2"), True) and s.get(sid("l1")).last_read_at is not None


def test_prompt_refresh_epochs_share_one_counter(store: Any):
    s = store.sessions
    assert s.request_prompt_refresh() == 1
    assert s.request_prompt_refresh(sid("one")) == 2
    assert (s.prompt_refresh_epoch(sid("one")), s.prompt_refresh_epoch(sid("other"))) == (2, 1)
    assert s.request_prompt_refresh() == 3 and s.prompt_refresh_epoch(sid("one")) == 3


def test_activity_stamps_are_monotonic_and_labels_clear(store: Any):
    s = store.sessions
    s.create(new("act"))
    s.touch_activity(sid("act"), 100.0, description="working", provenance="agent.compression")
    s.touch_activity(sid("act"), 50.0, description="older")
    record = s.get(sid("act"))
    assert (record.last_activity_at, record.last_activity_description) == (100.0, "working")
    s.clear_activity_labels(sid("act"))
    record = s.get(sid("act"))
    assert (record.last_activity_at, record.last_activity_description, record.last_activity_provenance) == \
        (100.0, "", "unknown")


# ------------------------------------------------------------------ listings


def test_list_projects_a_compression_root_and_backfills_missed_pins(store: Any):
    s = store.sessions
    for n in range(4):
        s.create(new(f"row-{n}"))
        add_messages(store, f"row-{n}", ("user", f"question {n}"), at=1000.0 + n)
    s.end(sid("row-3"), "compression")
    s.create(new("row-3-next", parent_session_id=sid("row-3")))
    s.set_pinned(sid("row-0"), True)
    rows = s.list_sessions(SessionQuery(include_pinned=True), SessionWindow(limit=2))
    ids = [str(e.session.session_id) for e in rows]
    assert ids[-1] == "row-0" and len(ids) == 3
    projected = next(e for e in rows if e.lineage_root_id == "row-3")
    assert projected.session.session_id == "row-3-next" and projected.continuation_kind == "compression"
    assert projected.lineage_ids == ("row-3", "row-3-next")
    assert next(e for e in rows if str(e.session.session_id) == "row-0").preview == "question 0"


def test_first_branch_message_starts_after_the_fork_point(store: Any):
    s = store.sessions
    s.create(new("src"))
    s.create(new("br", parent_session_id=sid("src"), lineage_kind=SessionLineageKind.BRANCH))
    copied = add_messages(store, "br", ("user", "copied question"))
    s.patch_model_config(sid("br"), {"_fork_after_row_id": copied[-1]})
    add_messages(store, "br", ("user", "the branch's own question"))
    entry = next(e for e in s.list_sessions(SessionQuery(), SessionWindow(limit=10))
                 if str(e.session.session_id) == "br")
    assert entry.first_branch_message == "the branch's own question"


def test_counts_and_census(store: Any):
    s = store.sessions
    s.create(new("c1", source="telegram"))
    s.create(new("c2"))
    s.create(new("c3"))
    s.set_archived(sid("c3"), True)
    assert s.count_sessions() == 2 and s.count_at_least(3) and not s.count_at_least(4)
    assert dict(s.count_by_source()) == {"telegram": 1, "cli": 1}
    assert s.resolve_id("c1") == "c1" and s.resolve_id("c") is None and s.resolve_id("t") is None


# ------------------------------------------------------------------ deletion delegates to the shared delete engine


def test_a_deleted_chat_leaves_none_of_its_text_in_receipts_results_or_prompts(store: Any):
    """A rewind receipt quotes the message taken back, a settled turn result holds a transcript copy (inline or
    spilled), and a prompt can quote the user; what an exact retry needs stays."""
    from persistence.sqlite_v2.authority._admissions_rows import encode_result, load_result
    from persistence.sqlite_v2.conversation._payloads import _PUT

    s = store.sessions
    for name, prompt in (("gone", "only gone's prompt"), ("sibling", "a shared prompt"), ("kept", "a shared prompt")):
        s.create(new(name, system_prompt=prompt))
    s.update_system_prompt(sid("gone"), "a shared prompt")
    history = [{"role": "user", "content": "private ask"}, {"role": "assistant", "content": "the reply"}]
    result = json.dumps(encode_result({"result": {"final_response": "the reply", "messages": history,
                                                  "last_reasoning": "private thought", "completed": True}, "usage": {}}))
    spilled = hashlib.sha256(result.encode()).hexdigest()
    store.holder().write(lambda conn: conn.execute(_PUT, (spilled, len(result), "application/json", result.encode(), 1.0)),
                         file="payloads")
    rewind = json.dumps({"session_id": "gone", "revision": 3, "target_message": {"session_id": "gone", "content": "private ask"}})
    rename = json.dumps({"session_id": "kept", "title": "Kept title"})

    def seed(conn: Any) -> None:
        for ordinal, (text, sha) in enumerate(((result, None), (None, spilled)), 1):
            conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, outcome, "
                         "payload_json, payload_digest, admitted_at, settled_at, result_text, result_sha256) "
                         "VALUES (?, 'gone', ?, 'p', ?, 'queue', 'terminal', 'completed', '{}', 'd', 1, 2, ?, ?)",
                         (f"t{ordinal}", ordinal, f"r{ordinal}", text, sha))
        for name, body in (("gone", rewind), ("kept", rename)):
            conn.execute(f"INSERT INTO receipts(key, kind, session_id, digest, result_json, created_at, {TYPED}) "
                         f"VALUES (?, 'mutation', ?, 'digest', ?, 1, {TYPED_SLOTS})",
                         (f"m-{name}", name, body, *receipt_typed_text(body)))
    store.holder().write(seed)
    assert s.delete(sid("gone"), media_root="") == ("gone",)
    stored = dict(raw(store, "SELECT key, result_json FROM receipts WHERE kind IN ('mutation', 'turn_tombstone')"))
    assert "private" not in "".join(stored.values())
    assert json.loads(stored["m-gone"]) == {"session_id": "gone", "revision": 3, "target_message": None}
    assert stored["m-kept"] == rename
    assert raw(store, f"SELECT {TYPED} FROM receipts WHERE key = 'm-gone'") == [receipt_typed_text(stored["m-gone"])]
    for turn in ("t1", "t2"):
        tomb = json.loads(stored[f"turn_tombstone:{turn}"])
        assert tomb["result_sha256"] is None
        assert load_result(tomb["result_text"])["result"] == {"final_response": "the reply", "messages": [], "completed": True}
    assert raw(store, "SELECT system_prompt FROM prefix_prompts") == [("a shared prompt",)]
    s.delete_many([sid("sibling"), sid("kept")], media_root="")
    assert raw(store, "SELECT (SELECT COUNT(*) FROM prefixes), (SELECT COUNT(*) FROM prefix_prompts)") == [(0, 0)]


def test_a_sweep_never_lets_a_generated_ids_retirement_expire(store: Any):
    """The search for a generated conversation's live session stops at the first id that is not retired, so the ids of
    an agent-to-agent, Bot Chat, header-less API or hosted-room conversation stay retired; any other swept id expires."""
    s = store.sessions
    api = "api-" + "0" * 16
    for name, source in (("a2a-1", "local"), ("a2a-2", "local"), ("bot", "local"), ("plain", "local"),
                         ("room", "bot_room"), (api, "api_server"), ("api-named", "api_server"), ("cli-1", "cli")):
        s.create(new(name, source))
        s.end(sid(name), "agent_close")

    def seed(conn: Any) -> None:
        for owner, request, lineage in (("a2a-1", "a2a:" + "0" * 64, ["a2a-1", "a2a-2"]), ("bot", "bot-chat:x", None),
                                        ("plain", "client-request", None)):
            body = {"session_id": owner, "request_id": request, "entry": {"session_id": (lineage or [owner])[-1]}}
            if lineage:
                body["lineage"] = lineage
            text = json.dumps(body)
            conn.execute(f"INSERT INTO receipts(key, kind, session_id, request_id, result_json, created_at, {TYPED}) "
                         f"VALUES (?, 'create', ?, ?, ?, 1, {TYPED_SLOTS})",
                         (f"create:{owner}", owner, request, text, *receipt_typed_text(text)))
    store.holder().write(seed)
    assert len(s.delete_empty(media_root="")) == 8
    fences = dict(raw(store, "SELECT session_id, expiring FROM receipts WHERE kind = 'retired_session'"))
    assert fences == {"a2a-1": 0, "a2a-2": 0, "bot": 0, "room": 0, api: 0, "plain": 1, "api-named": 1, "cli-1": 1}


def test_delete_runs_the_engine_inside_its_open_transaction_and_purges_after_commit(store: Any,
                                                                                    monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple] = []

    def engine(conn: Any, root_ids: Any, **options: Any) -> delete_engine.DeleteTxnResult:
        calls.append(("txn", conn.in_transaction, tuple(root_ids), options["mode"]))
        return delete_engine.DeleteTxnResult(mode=options["mode"], deleted=tuple(root_ids), docids=(1,))

    monkeypatch.setattr(delete_engine, "execute_delete_in_txn", engine)
    monkeypatch.setattr(delete_engine, "post_commit_purge", lambda holder, result: calls.append(("purge", result.docids)))
    assert store.sessions.delete(sid("d"), media_root="/m") == ("d",)
    assert store.sessions.delete_if_empty(sid("e"), media_root="/m") == ("e",)
    assert calls == [("txn", True, ("d",), "closure"), ("purge", (1,)), ("txn", True, ("e",), "if_empty"),
                     ("purge", (1,))]


@pytest.mark.parametrize("code,error", [("session_busy", AuthorityRefusal), ("guarded", SessionWriteGuarded)])
def test_an_engine_refusal_is_the_contracts_error(store: Any, monkeypatch: pytest.MonkeyPatch, code: str,
                                                   error: type):
    monkeypatch.setattr(delete_engine, "execute_delete_in_txn",
                        lambda conn, ids, **o: delete_engine.DeleteTxnResult(mode="closure", refusal=code))
    with pytest.raises(error):
        store.sessions.delete(sid("d"), media_root="/m")


# ------------------------------------------------------------------ lineage


def test_lineage_walks_follow_compression_edges_only(store: Any):
    s, lin = store.sessions, store.lineage
    s.create(new("r"))
    s.end(sid("r"), "compression")
    s.create(new("r2", parent_session_id=sid("r")))
    s.create(new("d", parent_session_id=sid("r2"), lineage_kind=SessionLineageKind.DELEGATE))
    assert (lin.tip(sid("r")), lin.chain(sid("r")), lin.lineage(sid("r2"))) == ("r2", ("r", "r2"), ("r", "r2"))
    assert lin.lineage(sid("d")) == ("d",) and lin.is_fork_child(sid("d")) and not lin.is_fork_child(sid("r2"))
    assert lin.conversation_root(sid("d")) == "r" and lin.resume_lineage_ids(sid("r2")) == ("r", "r2")
    assert lin.is_compression_child(s.get(sid("r2"))) and not lin.is_compression_child(s.get(sid("d")))
    assert s.delete_targets(sid("r2")) == ("r2", "d")
    assert lin.current_segments([sid("r"), sid("missing")]) == {"r": "r2"}


def test_compressor_counters_clamp_and_need_a_row(store: Any):
    lin = store.lineage
    store.sessions.create(new("cc"))
    lin.set_compression_fallback_streak(sid("cc"), -3)
    assert lin.compression_fallback_streak(sid("cc")) == 0
    assert lin.increment_compression_overload_streak(sid("cc")) == 1
    assert lin.increment_compression_overload_streak(sid("cc")) == 2
    assert lin.increment_compression_overload_streak(sid("none")) is None
    lin.set_compression_recovery_deadline(sid("cc"), 123.5)
    assert lin.compression_recovery_deadline(sid("cc")) == 123.5
    lin.set_compression_recovery_deadline(sid("cc"), None)
    assert lin.compression_recovery_deadline(sid("cc")) == 0.0


def test_reopen_orphaned_compression_needs_no_child_and_no_live_lease(store: Any):
    s, lin = store.sessions, store.lineage
    s.create(new("o"))
    s.end(sid("o"), "compression")
    now = time.time()
    store.holder().write(lambda c: c.execute(
        "INSERT INTO leases(session_id, resource, holder, acquired_at, expires_at) VALUES ('o', 'compaction', 'h', ?, ?)",
        (now, now + 60)))
    assert lin.reopen_orphaned_compression(sid("o")) is False
    store.holder().write(lambda c: c.execute("UPDATE leases SET expires_at = ? WHERE session_id = 'o'", (now - 1,)))
    assert lin.reopen_orphaned_compression(sid("o")) is True and s.get(sid("o")).ended_at is None


# ------------------------------------------------------------------ statement budgets


def test_get_reads_one_core_statement(store: Any):
    s = store.sessions
    s.create(new("g", model="m"))
    add_messages(store, "g", ("user", "q"), ("assistant", "a"))
    s.get(sid("g"))
    with measuring(store) as window:
        record = s.get(sid("g"))
    assert_within(window, 2, "sessions.get")
    assert window.count == 1 and record.message_count == 2          # the totals loaded after the window


def test_tip_of_an_uncompressed_session_is_a_probe(store: Any):
    store.sessions.create(new("tp"))
    with measuring(store) as window:
        assert store.lineage.tip(sid("tp")) == "tp"
    assert_within(window, 2, "lineage.tip")


def _seed_listed(store: Any, start: int, count: int) -> None:
    for n in range(start, start + count):
        store.sessions.create(new(f"list-{n:03d}"))
        add_messages(store, f"list-{n:03d}", ("user", f"question {n}"))


@pytest.mark.parametrize("preview,budget", [(False, 6), (True, 7)])
def test_list_fifty_is_constant_in_the_store_size(store: Any, preview: bool, budget: int):
    query = SessionQuery()
    _seed_listed(store, 0, 8)
    with measuring(store) as small:
        assert len(store.sessions.list_sessions(query, SessionWindow(limit=50), include_preview=preview)) == 8
    _seed_listed(store, 8, 52)
    with measuring(store) as large:
        rows = store.sessions.list_sessions(query, SessionWindow(limit=50), include_preview=preview)
    assert len(rows) == 50
    assert_within(large, budget, f"list(50) include_preview={preview}")
    assert_independent_of_n(small, large, f"list(50) include_preview={preview}")
    assert all(entry.preview for entry in rows) is preview


def test_list_with_branches_adds_one_batched_first_message_read(store: Any):
    _seed_listed(store, 0, 3)
    for n in range(4):
        store.sessions.create(new(f"b-{n}", parent_session_id=sid("list-000"), lineage_kind=SessionLineageKind.BRANCH))
        add_messages(store, f"b-{n}", ("user", f"branch {n}"))
    with measuring(store) as window:
        rows = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50))
    assert_within(window, 8, "list(50) with branches")
    assert {str(e.session.session_id): e.first_branch_message for e in rows if e.session.branched_from} == \
        {f"b-{n}": f"branch {n}" for n in range(4)}


def test_one_row_page_reads_a_bounded_window_of_the_store(store: Any):
    _seed_listed(store, 0, 40)
    with measuring(store) as page:
        rows = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=1))
    assert [str(e.session.session_id) for e in rows] == ["list-039"]
    assert rows[0].session.message_count == 1
    assert not any("WHERE id > ?" in sql and "LIMIT" not in sql and "json_each" not in sql
                   for sql, _ in page.statements), page.listing()
    with measuring(store) as recent:
        browsed = store.sessions.list_recent_sessions(RecentBrowseQuery(limit=10))
    assert len(browsed) == 10 and all(entry.message_count == 1 for entry in browsed)
    assert_within(recent, 6, "recent browse of ten")


# ------------------------------------------------------------------ fixes the adversarial review reproduced


def test_branch_first_message_follows_the_fork_marker_over_the_clock(store: Any):
    s = store.sessions
    s.create(new("src"))
    s.create(new("br", parent_session_id=sid("src"), lineage_kind=SessionLineageKind.BRANCH))
    s.patch_model_config(sid("br"), {"_fork_after_row_id": 0})
    add_messages(store, "br", ("user", "asked before the clock said so"), at=time.time() - 3600)
    entry = next(e for e in s.list_sessions(SessionQuery(), SessionWindow(limit=10)) if str(e.session.session_id) == "br")
    assert entry.first_branch_message == "asked before the clock said so"


def test_orphan_sweep_ends_compression_continuations_only(store: Any):
    s = store.sessions
    s.create(new("parent"))
    s.end(sid("parent"), "compression")
    s.create(new("branch", parent_session_id=sid("parent"), lineage_kind=SessionLineageKind.BRANCH))
    s.create(new("cont", parent_session_id=sid("parent")))
    add_messages(store, "branch", ("user", "q"))
    add_messages(store, "cont", ("user", "q"))
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET created_at = created_at - 8 * 86400 WHERE id IN ('branch', 'cont')"))
    assert store.lineage.finalize_orphaned_compression_children() == 1
    assert s.get(sid("branch")).ended_at is None and s.get(sid("cont")).end_reason == "orphaned_compression"


def _queue(store: Any, session_id: str, text: str, *, spilled: bool = False) -> None:
    (mid,) = add_messages(store, session_id, ("user", text))
    marker = json.dumps({"_queued_prompt": 1, "pad": "x" * (70_000 if spilled else 0)})
    if spilled:
        sha = hashlib.sha256(marker.encode()).hexdigest()
        store.holder().write(lambda conn: conn.execute(
            "INSERT OR IGNORE INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, ?, 'application/json', ?, 0)",
            (sha, len(marker), marker.encode())), file="payloads")
        cells = (mid, None, sha)
    else:
        cells = (mid, marker, None)
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO parts(message_id, ordinal, kind, format, audience, body, blob_sha256) "
        "VALUES (?, 7, 'annotation', 'json', 'display', ?, ?)",
        cells))


def test_queue_retirement_reads_spilled_markers(store: Any):
    s = store.sessions
    s.create(new("q"))
    _queue(store, "q", "first", spilled=True)
    assert s.retire_undrained_queue_rows(sid("q")) == 1
    assert s.retire_undrained_queue_rows(sid("q")) == 0


def test_reopen_retires_the_queue_and_reopens_in_one_transaction(store: Any, monkeypatch: pytest.MonkeyPatch):
    s = store.sessions
    s.create(new("r"))
    _queue(store, "r", "queued")
    s.end(sid("r"), "user_exit")
    holder = store.holder()
    real, writes = holder.write_txn, []

    def counted(*args: Any, **kwargs: Any) -> Any:
        writes.append(kwargs.get("file", "state"))
        return real(*args, **kwargs)
    monkeypatch.setattr(holder, "write_txn", counted)
    s.reopen(sid("r"))
    assert writes == ["state"] and s.get(sid("r")).ended_at is None
    assert s.retire_undrained_queue_rows(sid("r")) == 0


def test_ancestor_display_prefix_asks_for_the_display_view_and_drops_own_rows(store: Any,
                                                                              monkeypatch: pytest.MonkeyPatch):
    s = store.sessions
    s.create(new("a"))
    s.end(sid("a"), "compression")
    s.create(new("b", parent_session_id=sid("a")))
    (parent_row,) = add_messages(store, "a", ("user", "theirs"))
    (own_row,) = add_messages(store, "b", ("user", "mine"))
    asked = []

    def read_conversation(session_id: Any, request: Any) -> list[ConversationMessage]:
        asked.append(request)
        return [ConversationMessage(role="user", content="theirs", row_id=parent_row),
                ConversationMessage(role="user", content="mine", row_id=own_row)]
    monkeypatch.setattr(store.messages, "read_conversation", read_conversation)
    prefix = store.lineage.ancestor_display_prefix(sid("b"))
    assert [m.content for m in prefix] == ["theirs"] and prefix[0].row_id is None
    assert asked[0].view is TranscriptView.DISPLAY and asked[0].include_lineage


def test_conversation_root_climbs_every_link_in_one_statement(store: Any):
    s = store.sessions
    s.create(new("top"))
    s.create(new("mid", parent_session_id=sid("top"), lineage_kind=SessionLineageKind.BRANCH))
    s.create(new("leaf", parent_session_id=sid("mid"), lineage_kind=SessionLineageKind.DELEGATE))
    with measuring(store) as climb:
        assert store.lineage.conversation_root(sid("leaf")) == "top"
    assert_within(climb, 1, "conversation_root")
    assert store.lineage.conversation_root(sid("nowhere")) == "nowhere"


def test_recent_model_config_ids_walk_the_newest_sessions(store: Any):
    for n in range(30):
        store.sessions.create(new(f"c-{n:02d}", model_config={"k": n} if n % 10 == 0 else {}))
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET created_at = 1000 + CAST(substr(id, 3) AS INTEGER) WHERE id LIKE 'c-%'"))
    assert store.sessions.recent_model_config_key_ids("k", 2) == ("c-20", "c-10")


# ------------------------------------------------------------------ compression publish is one transaction


def _canonical_row(store: Any, session_id: str, text: str, *, uid: Optional[str] = None) -> tuple[int, int]:
    """A transcript row as the messages repository writes it (content in ordinal 4); returns its ``(id, seq)``."""
    def write(conn: Any) -> tuple[int, int]:
        mid, seq = conn.execute(
            "INSERT INTO messages(session_id, seq, kind, role, created_at, legacy_uid) "
            "SELECT ?1, COALESCE(MAX(seq), 0) + 1, 'message', 'assistant', ?2, ?3 FROM messages WHERE session_id = ?1 "
            "RETURNING id, seq", (session_id, time.time(), uid)).fetchone()
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 4, 'text', 'plain', ?)",
                     (mid, text))
        return int(mid), int(seq)
    return store.holder().write(write)


def _content_edit(store: Any, session_id: str, target_seq: int, text: str) -> None:
    def write(conn: Any) -> None:
        (eid,) = conn.execute(
            "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
            "SELECT ?1, MAX(seq) + 1, 'edit', ?2, ?3, ?3, 'content' FROM messages WHERE session_id = ?1 RETURNING id",
            (session_id, time.time(), target_seq)).fetchone()
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 4, 'text', 'plain', ?)",
                     (eid, text))
    store.holder().write(write)


def _transcript(store: Any, session_id: str) -> list[tuple]:
    """``(id, role, uid, content)`` of each transcript row of ``session_id``, in seq order, as stored (no edits)."""
    return raw(store, "SELECT m.id, m.role, m.legacy_uid, p.body FROM messages m JOIN parts p ON p.message_id = m.id "
                      "AND p.ordinal = 4 WHERE m.session_id = ? AND m.kind = 'message' ORDER BY m.seq", (session_id,))


def _counting_writes(store: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    holder, writes = store.holder(), []
    real = holder.write_txn

    def counted(*args: Any, **kwargs: Any) -> Any:
        writes.append(kwargs.get("file", "state"))
        return real(*args, **kwargs)
    monkeypatch.setattr(holder, "write_txn", counted)
    return writes


def test_publish_lands_child_handoff_and_tail_in_one_write(store: Any, monkeypatch: pytest.MonkeyPatch):
    s = store.sessions
    s.create(new("cp"))
    mark, mark_seq = _canonical_row(store, "cp", "old")
    blank_id, blank_seq = _canonical_row(store, "cp", "", uid="u-blank")
    _content_edit(store, "cp", blank_seq, "filled later")       # the concurrent flush repaired its blank row
    above, _ = _canonical_row(store, "cp", "above the ceiling")
    _content_edit(store, "cp", mark_seq, "")                      # a row below the mark is not copied
    writes = _counting_writes(store, monkeypatch)
    handoff = [NewMessage(role="user", content="summary", timestamp=10.0),
               NewMessage(role="assistant", content="tail", tool_calls=({"id": "c1", "type": "function",
                                                                          "function": {"name": "f", "arguments": "{}"}},),
                          timestamp=11.0),
               NewMessage(role="tool", content="result", tool_call_id="c1", tool_name="f", timestamp=12.0)]
    stamps = store.lineage.publish_compression_child(
        sid("cp"), CompressionChild(session_id=sid("cp-c"), source="cli"), handoff, require_compression_lease=False,
        watermark=mark, watermark_ceiling=blank_id)
    assert writes == ["state"]
    rows = _transcript(store, "cp-c")
    assert [r[3] for r in rows] == ["summary", "tail", "result", "filled later"]
    assert [p.id for p in stamps] == [r[0] for r in rows[:3]] and [p.message_uid for p in stamps] == [r[2] for r in rows[:3]]
    assert rows[3][0] not in (blank_id, above) and rows[3][2] == "u-blank"          # a fresh row keeping its uid
    assert stamps[2].tool_call_uid == stamps[1].tool_call_uids["c1"]
    call_seqs = raw(store, "SELECT p.kind, p.call_seq, m.seq FROM parts p JOIN messages m ON m.id = p.message_id "
                           "WHERE m.session_id = 'cp-c' AND p.kind IN ('tool_call', 'tool_result') ORDER BY m.seq")
    assert call_seqs[0][1] == call_seqs[0][2] and call_seqs[1][1] == call_seqs[0][2]  # the result names its call
    assert [r[3] for r in _transcript(store, "cp")] == ["old", "", "above the ceiling"]  # the parent keeps its rows
    assert s.get(sid("cp")).end_reason == "compression" and store.lineage.tip(sid("cp")) == "cp-c"


def test_a_compression_child_carries_the_conversation_config_keys(store: Any):
    """A rotation carries the legacy store's conversation keys, the publisher's own value winning (main e1fb9405d2,
    d6a81078aa, ea71a68abb); a branch or reset copy published the same way and every child ``create`` makes start
    without them."""
    s = store.sessions
    keys = {"onboarding_run": {"step": "name"}, "prompt_refresh_epoch": 3, "_chat_adopted": True,
            "cron_inbox": {"job_id": "j1"}, "cron_inbox_continued": True, "_worktrees": [{"path": "/w/lane"}]}
    assert set(_CONVERSATION_KEYS) == set(_CONVERSATION_MODEL_CONFIG_KEYS) == set(keys)

    def published(parent: str, **config: Any) -> dict[str, Any]:
        s.create(new(parent, model_config={**keys, "other": 1}))
        store.lineage.publish_compression_child(
            sid(parent), CompressionChild(session_id=sid(f"{parent}-c"), source="cli", model_config=config),
            [NewMessage(role="user", content="summary")], require_compression_lease=False)
        return dict(s.get(sid(f"{parent}-c")).model_config or {})
    assert published("ck") == keys
    assert published("own", prompt_refresh_epoch=4, mine=1) == {**keys, "prompt_refresh_epoch": 4, "mine": 1}
    assert published("worker", _delegate_from="chat") == {**keys, "_delegate_from": "chat"}  # a worker's own rotation
    for marker in ("_branched_from", "_reset_from"):
        assert published(f"par{marker}", **{marker: f"par{marker}"}) == {marker: f"par{marker}"}
    s.create(new("live", model_config=keys))
    for kind in SessionLineageKind:
        s.create(new(f"made-{kind.value}", parent_session_id=sid("live"), lineage_kind=kind))
        assert not set(keys) & set(s.get(sid(f"made-{kind.value}")).model_config or {})


def test_a_publish_that_fails_midway_leaves_nothing(store: Any, monkeypatch: pytest.MonkeyPatch):
    store.sessions.create(new("cf"))
    mark, _ = _canonical_row(store, "cf", "old")
    _canonical_row(store, "cf", "tail")

    def crash(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("process died while copying the tail")
    monkeypatch.setattr("persistence.sqlite_v2.conversation.lineage.copy_tail", crash)
    with pytest.raises(RuntimeError):
        store.lineage.publish_compression_child(sid("cf"), CompressionChild(session_id=sid("cf-c"), source="cli"),
                                                [NewMessage(role="user", content="summary")],
                                                require_compression_lease=False, watermark=mark)
    assert store.sessions.get(sid("cf-c")) is None and store.sessions.get(sid("cf")).ended_at is None
    assert raw(store, "SELECT COUNT(*) FROM messages WHERE session_id = 'cf-c'") == [(0,)]


def test_a_handoff_body_over_the_spill_size_lives_in_payloads(store: Any, monkeypatch: pytest.MonkeyPatch):
    store.sessions.create(new("sp"))
    writes = _counting_writes(store, monkeypatch)
    big = "x" * (_session_handoff.SPILL_BYTES + 10)
    store.lineage.publish_compression_child(sid("sp"), CompressionChild(session_id=sid("sp-c"), source="cli"),
                                            [NewMessage(role="user", content=big)], require_compression_lease=False)
    assert writes == ["payloads", "state"]
    ((body, sha),) = raw(store, "SELECT p.body, p.blob_sha256 FROM parts p JOIN messages m ON m.id = p.message_id "
                                "WHERE m.session_id = 'sp-c' AND p.ordinal = 4")
    assert len(body) == _session_handoff.PREVIEW_CHARS and sha == hashlib.sha256(big.encode()).hexdigest()
    with store.holder().read() as conn:
        assert conn.execute("SELECT size FROM pl.payloads WHERE sha256 = ?", (sha,)).fetchone()[0] == len(big)


# ------------------------------------------------------------------ bounded listings and walks


def test_live_listing_facts_read_counts_in_one_batch(store: Any):
    _seed_listed(store, 0, 10)
    with measuring(store) as one:
        facts = store.sessions.live_listing_facts([sid("list-000")])
        assert facts.rows[sid("list-000")].message_count == 1
    with measuring(store) as ten:
        facts = store.sessions.live_listing_facts([sid(f"list-{n:03d}") for n in range(10)])
        assert all(row.message_count == 1 for row in facts.rows.values()) and len(facts.rows) == 10
    assert_independent_of_n(one, ten, "live_listing_facts")


def _fold_rollup(store: Any) -> None:
    """A current rollup (one row per session at its live count, watermarks at the store's head): no tail to read."""
    with store.holder().read() as conn:
        rows = conn.execute("SELECT s.id, COUNT(m.id), COALESCE(MAX(m.seq), 0), s.created_at FROM sessions s "
                            "LEFT JOIN messages m ON m.session_id = s.id AND m.kind = 'message' GROUP BY s.id").fetchall()
        head = conn.execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()[0]

    def write(conn: Any) -> None:
        conn.executemany("INSERT OR REPLACE INTO session_rollup(session_id, head_seq, live_count, tool_call_count, "
                         "last_activity_at, entry_count) VALUES (?, ?, ?, 0, ?, ?)",
                         [(r[0], r[2], r[1], r[3], r[1]) for r in rows])
        conn.execute("INSERT OR REPLACE INTO rollup_state(singleton, msg_through, runtime_through, folded_at, "
                     "session_count) VALUES (1, ?, ?, ?, ?)", (head, time.time() + 60, time.time() + 60, len(rows)))
    store.holder().write(write, file="projections")


@pytest.mark.parametrize("folded", [False, True], ids=["tail", "rollup"])
def test_a_chat_whose_only_message_is_kept_from_the_model_stays_listed(store: Any, folded: bool):
    """A new chat whose one message was refused, or stopped before its turn began, clears a floor of one message; a chat
    whose message was undone does not (main e83155cc7d8)."""
    for name in ("kept", "undone", "empty"):
        store.sessions.create(new(name))
    for name in ("kept", "undone"):
        store.messages.append(sid(name), NewMessage("user", "my question"))
    assert store.messages.retain_refused_turn_for_display(sid("kept"), notice="not processed")
    store.messages.rewind_user_turn(sid("undone"), 0)
    if folded:
        _fold_rollup(store)
        store.holder().write(lambda conn: conn.execute("UPDATE session_rollup SET live_count = 0"), file="projections")
    for order in (SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE):
        for limit in (5, None):
            listed = {floor: [str(e.session.session_id) for e in store.sessions.list_sessions(
                SessionQuery(min_message_count=floor, order=order), SessionWindow(limit=limit))] for floor in (1, 2)}
            assert listed == {1: ["kept"], 2: []}
    assert [store.sessions.count_sessions(SessionCountQuery(min_message_count=floor)) for floor in (1, 2)] == [1, 0]


def test_an_unarchived_page_behind_archived_sessions_reads_one_window(store: Any):
    store.sessions.create(new("visible"))
    for n in range(79):
        store.sessions.create(new(f"arch-{n:02d}"))
        store.sessions.set_archived(sid(f"arch-{n:02d}"), True)
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET created_at = created_at + 100 WHERE id LIKE 'arch-%'"))
    _fold_rollup(store)
    for order in (SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE):
        query = dataclasses.replace(SessionQuery(), order=order)
        with measuring(store) as page:
            rows = store.sessions.list_sessions(query, SessionWindow(limit=1))
        assert [str(e.session.session_id) for e in rows] == ["visible"]
        walks = [sql for sql, _ in page.statements if "sessions_created" in sql or "session_rollup_recent" in sql]
        assert len(walks) == 1, page.listing()
    archived_only = dataclasses.replace(SessionQuery(), archived_only=True)
    assert len(store.sessions.list_sessions(archived_only, SessionWindow(limit=100))) == 79


def test_model_config_ids_are_one_bounded_statement(store: Any):
    store.sessions.create(new("keyed", model_config={"wanted": 1}))
    for n in range(80):
        store.sessions.create(new(f"other-{n:02d}", model_config={"other": n}))
    store.sessions.create(new("ended", model_config={"wanted": 2}))
    store.sessions.end(sid("ended"), "compression")
    store.holder().write(lambda conn: conn.execute("UPDATE sessions SET created_at = created_at + 100 WHERE id != 'keyed'"))
    with measuring(store) as window:
        assert store.sessions.recent_model_config_key_ids("wanted", 1) == ("keyed",)
    assert_within(window, 1, "recent_model_config_key_ids")
    assert store.sessions.recent_model_config_key_ids("wanted.nested", 5) == ()


def test_descendants_read_the_chain_in_one_statement(store: Any):
    s = store.sessions
    s.create(new("n0"))
    for n in range(1, 10):
        s.end(sid(f"n{n - 1}"), "compression")
        s.create(new(f"n{n}", parent_session_id=sid(f"n{n - 1}")))
    s.create(new("fork", parent_session_id=sid("n3"), lineage_kind=SessionLineageKind.BRANCH))
    with measuring(store) as window:
        edges = s.descendants(sid("n0"))
    assert_within(window, 1, "descendants")
    assert [str(e.session_id) for e in edges] == [f"n{n}" for n in range(10)]
    assert [str(e.parent_session_id) if e.parent_session_id else None for e in edges] == \
        [None] + [f"n{n}" for n in range(9)]
    assert [str(e.session_id) for e in s.descendants(sid("n8"))] == ["n8", "n9"] and s.descendants(sid("nope")) == ()


def _compression_chain(store: Any, prefix: str, length: int) -> list[SessionId]:
    """A compression chain of ``length`` sessions (each but the last ended by compression), with a branch off its
    root; returns the chain's ids root first."""
    s = store.sessions
    s.create(new(f"{prefix}0"))
    for n in range(1, length):
        s.end(sid(f"{prefix}{n - 1}"), "compression")
        s.create(new(f"{prefix}{n}", parent_session_id=sid(f"{prefix}{n - 1}")))
    s.create(new(f"{prefix}-fork", parent_session_id=sid(f"{prefix}0"), lineage_kind=SessionLineageKind.BRANCH))
    return [sid(f"{prefix}{n}") for n in range(length)]


def test_chain_walks_are_constant_in_the_chain_length(store: Any):
    """The compression walks (chain, tip, lineage, resume lineage, resume target, tool root and the worker's
    lineage view built from them) read the chain's component once: the statement count does not grow per hop."""
    windows: dict[int, Any] = {}
    for length in (2, 6):
        chain = _compression_chain(store, f"cw{length}-", length)
        root, tip = chain[0], chain[-1]
        lineage = store.lineage
        assert lineage.chain(root) == tuple(chain) and lineage.tip(root) == tip
        lineage.lineage(root)                                         # warm the reader pool
        with measuring(store) as window:
            assert lineage.chain(root) == tuple(chain)
            assert lineage.tip(root) == tip
            assert lineage.lineage(tip) == tuple(chain)
            assert lineage.resume_lineage_ids(tip) == tuple(chain)
            assert lineage.resolve_resume_target(root) == tip
            assert lineage.tool_rotation_root(tip) == tip
            assert lineage.conversation_root(tip) == root
        windows[length] = window
    assert_independent_of_n(windows[2], windows[6], "the compression chain walks")


def test_longest_session_counts_entries_of_any_visibility(store: Any):
    store.sessions.create(new("long"))
    store.sessions.create(new("short"))
    _fold_rollup(store)
    store.holder().write(lambda conn: conn.executemany(
        "UPDATE session_rollup SET entry_count = ?, live_count = ? WHERE session_id = ?",
        [(10, 1, "long"), (3, 3, "short")]), file="projections")
    assert store.sessions.longest_session_id() == "long"


# ------------------------------------------------------------------ listings bounded across compression chains


def _compressed_pairs(store: Any, start: int, count: int) -> None:
    """``count`` roots each ended by compression and continued by one child with a message."""
    for n in range(start, start + count):
        store.sessions.create(new(f"root-{n:03d}"))
        store.sessions.end(sid(f"root-{n:03d}"), "compression")
        store.sessions.create(new(f"tip-{n:03d}", parent_session_id=sid(f"root-{n:03d}")))
        add_messages(store, f"tip-{n:03d}", ("user", f"q {n}"))


@pytest.mark.parametrize("order", [SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE])
def test_list_fifty_compressed_roots_reads_their_chains_in_one_statement(store: Any, order: SessionOrder):
    query = dataclasses.replace(SessionQuery(), order=order)
    _compressed_pairs(store, 0, 5)
    with measuring(store) as small:
        assert len(store.sessions.list_sessions(query, SessionWindow(limit=50), include_preview=False)) == 5
    _compressed_pairs(store, 5, 50)
    with measuring(store) as large:
        rows = store.sessions.list_sessions(query, SessionWindow(limit=50), include_preview=False)
    assert len(rows) == 50 and all(str(e.session.session_id).startswith("tip-") for e in rows)
    assert all(str(e.lineage_root_id).startswith("root-") for e in rows)
    assert_within(large, 6, f"list(50) of compressed roots, {order}")
    assert_independent_of_n(small, large, f"list(50) of compressed roots, {order}")


def test_local_reset_lineages_are_read_in_one_batch(store: Any):
    def seed(count: int, start: int) -> None:
        for n in range(start, start + count):
            first, second = f"loc-{n:02d}-a", f"loc-{n:02d}-b"
            store.sessions.create(new(first, source="local"))
            store.sessions.end(sid(first), "session_reset")
            store.sessions.create(new(second, source="local"))
            receipt = json.dumps({"session_id": second, "lineage": [first, second]})
            store.holder().write(lambda conn, s=second, r=receipt: conn.execute(
                f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) "
                f"VALUES (?, 'create', ?, ?, 1, {TYPED_SLOTS})", (f"create:{s}", s, r, *receipt_typed_text(r))))
    seed(2, 0)
    with measuring(store) as small:
        store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50), include_preview=False)
    seed(12, 2)
    with measuring(store) as large:
        rows = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50), include_preview=False)
    assert not any(str(e.session.session_id).endswith("-a") for e in rows)
    assert_independent_of_n(small, large, "list(50) with local reset lineages")


def test_a_recency_page_ranks_by_message_time_over_a_newer_creation(store: Any):
    old = time.time() - 86_400
    store.sessions.create(new("newest"))
    add_messages(store, "newest", ("user", "fresh"))
    for n in range(25):
        store.sessions.create(new(f"other{n}"))
        add_messages(store, f"other{n}", ("user", "stale"), at=old + n)
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET created_at = created_at - 7200 WHERE id = 'newest'"))
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET created_at = created_at + 60 WHERE id LIKE 'other%'"))
    query = dataclasses.replace(SessionQuery(), order=SessionOrder.LAST_ACTIVE)
    unbounded = [str(e.session.session_id) for e in store.sessions.list_sessions(query, SessionWindow(limit=None))]
    assert unbounded[0] == "newest"
    for limit in (1, 3, 30):
        assert [str(e.session.session_id) for e in store.sessions.list_sessions(query, SessionWindow(limit=limit))] \
            == unbounded[:limit]


def test_listing_counts_read_the_rollup_row_and_its_tail(store: Any):
    store.sessions.create(new("counted"))
    add_messages(store, "counted", ("user", "a"), ("assistant", "b"))
    _fold_rollup(store)
    store.holder().write(lambda conn: conn.execute(
        "UPDATE session_rollup SET live_count = 40 WHERE session_id = 'counted'"), file="projections")

    def listed() -> int:
        (entry,) = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), include_preview=False)
        return entry.session.message_count
    assert listed() == 40                                   # the row is read, the history is not walked
    add_messages(store, "counted", ("user", "c"))
    assert listed() == 41                                   # plus the entry past the row's head
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
        "SELECT 'counted', MAX(seq) + 1, 'rewind', 1, 3, 3 FROM messages WHERE session_id = 'counted'"))
    assert listed() == 2                                    # a retracting tail walks the log


def _cron_turn(store: Any, session_id: str, request_id: str) -> None:
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
        "payload_digest, admitted_at, settled_at) VALUES (?, ?, 1, ?, ?, 'queue', 'terminal', '{}', 'd', 1, 2)",
        (f"turn-{session_id}", session_id, CRON_PRINCIPAL_ID, request_id)))


def test_cron_history_reads_the_jobs_own_ranges(store: Any):
    store.sessions.create(new("run-1", source="cron"))
    _cron_turn(store, "run-1", "cron:job:e1")
    store.sessions.create(new("cron_job_20260101_000000", source="cron"))

    def unrelated(count: int, start: int) -> None:
        for n in range(start, start + count):
            store.sessions.create(new(f"other-cron-{n}", source="cron"))
            _cron_turn(store, f"other-cron-{n}", f"cron:other:e{n}")
    unrelated(1, 0)
    with measuring(store) as small:
        runs = store.sessions.list_cron_job_runs("job", SessionWindow(limit=10))
    assert {(str(r.entry.session.session_id), r.cron_execution_id) for r in runs} == {
        ("run-1", "e1"), ("cron_job_20260101_000000", None)}
    with measuring(store) as absent_small:
        assert store.sessions.list_cron_job_runs("absent", SessionWindow(limit=1)) == ()
    unrelated(20, 1)
    with measuring(store) as large:
        assert len(store.sessions.list_cron_job_runs("job", SessionWindow(limit=10))) == 2
    with measuring(store) as absent_large:
        assert store.sessions.list_cron_job_runs("absent", SessionWindow(limit=1)) == ()
    assert_independent_of_n(small, large, "list_cron_job_runs")
    assert_independent_of_n(absent_small, absent_large, "list_cron_job_runs of an absent job")


# ------------------------------------------------------------------ display semantics of the listing reads


def _part(store: Any, message_id: int, ordinal: int, kind: str, fmt: str, body: str, **cells: Any) -> None:
    columns = ["message_id", "ordinal", "kind", "format", "body", *cells]
    store.holder().write(lambda conn: conn.execute(
        f"INSERT INTO parts({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
        (message_id, ordinal, kind, fmt, body, *cells.values())))


def test_picker_replies_show_display_content_and_keep_tool_calling_rows(store: Any):
    store.sessions.create(new("pk"))
    (shown,) = add_messages(store, "pk", ("assistant", "shown"))
    _part(store, shown, 5, "text", "plain", "model-only", audience="model")
    assert store.sessions.picker_session_facts([], [], [sid("pk")]).last_replies[sid("pk")] == "shown"
    text = "[CONTEXT COMPACTION — REFERENCE ONLY] The prior turns were compacted.\n\n## Historical Task Snapshot\n- x"
    (calling,) = add_messages(store, "pk", ("assistant", text))
    _part(store, calling, 100, "tool_call", "json", "{}", call_id="c1", call_seq=1, tool_name="shell")
    assert store.sessions.picker_session_facts([], [], [sid("pk")]).last_replies[sid("pk")].startswith(
        "[CONTEXT COMPACTION")
    (hidden,) = add_messages(store, "pk", ("assistant", "scaffolding"))
    _part(store, hidden, 8, "annotation", "hermes.display_kind", "hidden", audience="display")
    assert store.sessions.picker_session_facts([], [], [sid("pk")]).last_replies[sid("pk")].startswith(
        "[CONTEXT COMPACTION")


def test_first_branch_message_skips_hidden_rows(store: Any):
    s = store.sessions
    s.create(new("src"))
    s.create(new("br", parent_session_id=sid("src"), lineage_kind=SessionLineageKind.BRANCH))
    s.patch_model_config(sid("br"), {"_fork_after_row_id": 0})
    (private,) = add_messages(store, "br", ("user", "private"))
    _part(store, private, 8, "annotation", "hermes.display_kind", "hidden", audience="display")
    add_messages(store, "br", ("user", "public"))
    entry = next(e for e in s.list_sessions(SessionQuery(), SessionWindow(limit=10)) if str(e.session.session_id) == "br")
    assert entry.first_branch_message == "public"


# ------------------------------------------------------------------ records and the queue


def test_a_replaced_lazy_record_reads_its_counts(store: Any):
    store.sessions.create(new("lz"))
    add_messages(store, "lz", ("user", "a"))
    record = dataclasses.replace(store.sessions.get(sid("lz")), title="overridden")
    assert (record.title, record.message_count) == ("overridden", 1)


def test_queue_retirement_reads_a_spilled_marker_past_its_inline_preview(store: Any):
    s = store.sessions
    s.create(new("qs"))
    (mid,) = add_messages(store, "qs", ("user", "queued"))
    marker = json.dumps({"_queued_prompt": 1, "padding": "x" * 70_000})
    sha = hashlib.sha256(marker.encode()).hexdigest()
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, ?, 'application/json', ?, 0)",
        (sha, len(marker), marker.encode())), file="payloads")
    _part(store, mid, 7, "annotation", "json", marker[:_session_handoff.PREVIEW_CHARS], blob_sha256=sha,
          audience="display")
    assert s.retire_undrained_queue_rows(sid("qs")) == 1


def _display_edit(store: Any, session_id: str, target_seq: int, metadata: str) -> None:
    def write(conn: Any) -> None:
        (eid,) = conn.execute(
            "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
            "SELECT ?1, MAX(seq) + 1, 'edit', ?2, ?3, ?3, 'display' FROM messages WHERE session_id = ?1 RETURNING id",
            (session_id, time.time(), target_seq)).fetchone()
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, audience, body) "
                     "VALUES (?, 7, 'annotation', 'json', 'display', ?)", (eid, metadata))
    store.holder().write(write)


def test_queue_retirement_reads_the_marker_its_latest_edit_left(store: Any):
    s = store.sessions
    s.create(new("qe"))
    _queue(store, "qe", "drained")
    (seq,) = raw(store, "SELECT MAX(seq) FROM messages WHERE session_id = 'qe'")[0]
    _display_edit(store, "qe", seq, "{}")
    assert s.retire_undrained_queue_rows(sid("qe")) == 0


# ------------------------------------------------------------------ listings: hidden rows, id search, scaffolds


def test_hidden_rows_stay_out_of_the_walk(store: Any):
    _seed_listed(store, 0, 50)
    for n in range(110):
        store.sessions.create(new(f"hid-{n:03d}"))
        store.sessions.set_hidden(sid(f"hid-{n:03d}"), True)
    with measuring(store) as page:
        rows = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50), include_preview=False)
    assert len(rows) == 50 and not any(str(e.session.session_id).startswith("hid-") for e in rows)
    assert_within(page, 6, "list(50) behind hidden rows")


def test_listing_counts_stay_on_the_rollup_past_a_count_neutral_edit(store: Any):
    store.sessions.create(new("counted"))
    add_messages(store, "counted", ("user", "a"), ("assistant", "b"))
    _fold_rollup(store)
    store.holder().write(lambda conn: conn.execute(
        "UPDATE session_rollup SET live_count = 40 WHERE session_id = 'counted'"), file="projections")
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
        "SELECT 'counted', MAX(seq) + 1, 'edit', 1, 1, 1, 'deactivate' FROM messages WHERE session_id = 'counted'"))
    (entry,) = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), include_preview=False)
    assert entry.session.message_count == 40


def test_an_exact_id_match_comes_first_within_the_recency_window(store: Any):
    store.sessions.create(new("work"))
    for n in range(1, 4):
        store.sessions.create(new(f"work-{n}"))
        add_messages(store, f"work-{n}", ("user", "newer"))
    assert [str(e.session.session_id) for e in store.sessions.search_by_id("work", limit=1)] == ["work"]
    assert str(store.sessions.search_by_id("WORK-3", limit=5)[0].session.session_id) == "work-3"


def test_a_scaffolded_sessions_content_is_its_whole_first_turn(store: Any):
    store.sessions.create(new("sc"))
    body = SKILL_SCAFFOLD_PREFIX + "x" * 70_000
    sha = hashlib.sha256(body.encode()).hexdigest()
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, ?, 'text/plain', ?, 0)",
        (sha, len(body), body.encode())), file="payloads")

    def write(conn: Any) -> None:
        conn.execute("UPDATE sessions SET title = 'scaffolded' WHERE id = 'sc'")
        (mid,) = conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                              "VALUES ('sc', 1, 'message', 'user', 1) RETURNING id").fetchone()
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body, blob_sha256) "
                     "VALUES (?, 4, 'text', 'plain', ?, ?)", (mid, body[:_session_handoff.PREVIEW_CHARS], sha))
    store.holder().write(write)
    (found,) = store.sessions.list_skill_scaffolded_sessions(limit=5)
    assert (str(found.session_id), found.content) == ("sc", body)


def test_a_recent_browse_interrupts_a_statement_running_past_its_deadline(store: Any,
                                                                           monkeypatch: pytest.MonkeyPatch):
    from persistence.conversation.sessions import RecentBrowseTimeout
    from persistence.sqlite_v2.conversation import _session_listing

    _seed_listed(store, 0, 5)
    ticks = iter([0.0, 0.0])
    monkeypatch.setattr(_session_listing, "_clock", lambda: next(ticks, 1e12))
    monkeypatch.setattr(_session_listing, "_DEADLINE_STEPS", 1)
    with pytest.raises(RecentBrowseTimeout):
        store.sessions.list_recent_sessions(RecentBrowseQuery(limit=3, timeout_seconds=10))
    monkeypatch.undo()
    assert len(store.sessions.list_recent_sessions(RecentBrowseQuery(limit=3))) == 3


def test_a_recent_browse_refuses_a_connection_it_cannot_interrupt():
    from persistence.sqlite_v2.conversation import _session_listing

    class NoHandle:
        """A connection-like object without the SQLite handle a deadline needs."""

    with pytest.raises(TypeError, match="deadline cannot be enforced"), _session_listing._interrupted_at(NoHandle(), 0.0):
        pass


def _stamp(store: Any, session_id: str, at: Optional[float]) -> None:
    """Set (or with None clear) the session's activity stamp."""
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO session_runtime(session_id, activity_at, updated_at) VALUES (?1, ?2, 0) "
        "ON CONFLICT(session_id) DO UPDATE SET activity_at = excluded.activity_at", (session_id, at)))


def _seed_browse(store: Any) -> dict[str, float]:
    """Sessions under every walk part: stamped, unstamped (keyed by start), an untrusted start, delegates stamped
    newest of all, a hidden and an archived one, each message written at its session's key; returns each listable
    session's rank key."""
    keys: dict[str, float] = {}
    for n in range(12):
        store.sessions.create(new(f"deleg-{n:02d}", model_config={"_delegate_from": "root"}))
        add_messages(store, f"deleg-{n:02d}", ("user", f"sub task {n}"), at=9000.0 + n)
        _stamp(store, f"deleg-{n:02d}", 9000.0 + n)
    for n in range(6):
        store.sessions.create(new(f"live-{n}"))
        add_messages(store, f"live-{n}", ("user", f"question {n}"), at=5000.0 + 10 * n)
        _stamp(store, f"live-{n}", 5000.0 + 10 * n)
        keys[f"live-{n}"] = 5000.0 + 10 * n
    for n in range(4):
        store.sessions.create(new(f"cold-{n}"))
        add_messages(store, f"cold-{n}", ("user", f"old question {n}"), at=5005.0 + 10 * n)
        _stamp(store, f"cold-{n}", None)
        store.holder().write(lambda conn, n=n: conn.execute(
            "UPDATE sessions SET created_at = ? WHERE id = ?", (5005.0 + 10 * n, f"cold-{n}")))
        keys[f"cold-{n}"] = 5005.0 + 10 * n
    store.sessions.create(new("untrusted"))
    add_messages(store, "untrusted", ("user", "from the future"), at=1.0)
    _stamp(store, "untrusted", None)
    store.holder().write(lambda conn: conn.execute("UPDATE sessions SET created_at = 5e9 WHERE id = 'untrusted'"))
    keys["untrusted"] = 0.0
    for name, setter in (("hidden", "set_hidden"), ("archived", "set_archived")):
        store.sessions.create(new(name))
        add_messages(store, name, ("user", name), at=9999.0)
        _stamp(store, name, 9999.0)
        getattr(store.sessions, setter)(sid(name), True)
    return keys


def test_the_activity_walk_returns_the_exact_top_by_activity_or_start(store: Any):
    from persistence.sqlite_v2.conversation import _session_graph

    keys = _seed_browse(store)
    ranked = sorted(keys, key=lambda s: (keys[s], s), reverse=True)
    with store.holder().read() as conn:
        for limit in (1, 3, 7, len(keys), len(keys) + 5):
            found = _session_graph.activity_nodes(conn, limit=limit, archived=False, hidden=False,
                                                  exclude_delegates=True)
            assert sorted(n.id for n in found) == sorted(ranked[:limit])
            assert all(float(n["walk_key"]) == n.activity_or_start() for n in found)
        every = _session_graph.activity_nodes(conn, limit=100)
    assert {n.id for n in every} >= {f"deleg-{n:02d}" for n in range(12)} | {"hidden", "archived"}


def test_a_recent_browse_behind_many_delegates_lists_in_one_walk(store: Any):
    keys = _seed_browse(store)
    with measuring(store) as browse:
        rows = store.sessions.list_recent_sessions(RecentBrowseQuery(limit=4, candidate_limit=6))
    assert [str(r.session_id) for r in rows] == sorted(keys, key=lambda s: (keys[s], s), reverse=True)[:4]
    walks = [sql for sql, _ in browse.statements if "session_runtime_activity" in sql]
    assert len(walks) == 1, browse.listing()


def test_a_delegate_marker_only_drops_a_node_the_decode_would_read(store: Any):
    """The walk's SQL marker test leaves every config whose decoded marker is None to the caller: a null marker, a
    duplicate key whose last value is null (the decode keeps the last), and a marker followed by a NUL (SQLite's JSON
    reader stops at it, the decode refuses the whole text)."""
    from persistence.sqlite_v2.conversation import _session_graph

    for name, config in (("null", '{"_delegate_from": null}'), ("dup", '{"_delegate_from": "p", "_delegate_from": null}'),
                         ("nul", '{"_delegate_from": "p"}\x00'), ("set", '{"_delegate_from": "p"}'),
                         ("plain", '{"k": 1}')):
        store.sessions.create(new(name, model_config={"seed": name}))
        add_messages(store, name, ("user", name))
        store.holder().write(lambda conn, name=name, config=config: conn.execute(
            "UPDATE prefixes SET model_config_json = ? WHERE sha256 = (SELECT prefix_sha256 FROM messages "
            "WHERE session_id = ? AND kind = 'prefix')", (config, name)))
    with store.holder().read() as conn:
        found = {n.id: n for n in _session_graph.activity_nodes(conn, limit=10, exclude_delegates=True)}
    assert set(found) == {"null", "dup", "nul", "plain"}
    assert all(n.config.get("_delegate_from") is None for n in found.values())


def test_the_handoffs_scalar_spelling_is_a_registered_statement():
    assert sql_registry.is_registered(_session_handoff._AS_TEXT)
    assert _session_handoff._as_sqlite_text(3) == "3"


# ------------------------------------------------------------------ every statement registered, in its own module


def test_every_session_statement_is_declared_by_its_own_module():
    own = [s for s in sql_registry.all_statements() if s.module in OWN_MODULES]
    assert len(own) > 80
    for statement in own:
        assert statement.cls in sql_registry.CLASSES
        assert statement.expect is None or statement.reason, statement.name
    assert {s.module for s in own} == OWN_MODULES


def test_the_core_row_is_one_registered_statement():
    assert sql_registry.is_registered(_session_rows._ONE) and sql_registry.get("p1.get.core").sql == _session_rows._ONE


def test_folded_listing_keeps_subagents_and_search_keeps_launched_turn_stubs(store: Any):
    from persistence.sqlite_v2.projections import rollup

    store.sessions.create(new("par"))
    add_messages(store, "par", ("user", "parent msg"))
    store.sessions.create(new("sub", parent_session_id=sid("par"), model_config={"_delegate_from": "par"}))
    add_messages(store, "sub", ("user", "subagent msg"))
    store.sessions.create(new("launched"))
    later = time.time() + 60.0
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
        "payload_digest, admitted_at) VALUES ('t1', 'launched', 1, 'local', 'r1', 'queue', 'queued', '{}', 'd', ?)",
        (later,),
    ))
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET created_at = ? WHERE id = 'launched'", (later,),
    ))
    rollup.fold_now(store.holder())

    bounded = [str(e.session.session_id) for e in store.sessions.list_sessions(
        SessionQuery(order=SessionOrder.LAST_ACTIVE, include_subagents=True, min_message_count=1),
        SessionWindow(limit=10), include_preview=False,
    )]
    unbounded = [str(e.session.session_id) for e in store.sessions.list_sessions(
        SessionQuery(order=SessionOrder.LAST_ACTIVE, include_subagents=True, min_message_count=1),
        SessionWindow(limit=None), include_preview=False,
    )]
    assert "sub" in bounded and bounded == unbounded

    resumed = [str(e.session.session_id) for e in store.sessions.search_sessions(
        skip_launch_stubs=True, window=SessionWindow(limit=1),
    )]
    assert resumed == ["launched"]


@pytest.mark.parametrize("marker, kind", [("_reset_from", "reset"), ("_branched_from", "branch"),
                                          ("_delegate_from", "delegation")])
def test_a_child_named_only_by_its_config_marker_is_no_continuation(store: Any, marker: str, kind: str):
    """The gateway's /new, a TUI or CLI branch and an in-process sub-agent pass the marker and no ``lineage_kind``."""
    from persistence.conversation.messages import TranscriptRead

    store.sessions.create(new("parent"))
    store.messages.append(sid("parent"), NewMessage("user", "the parent's message"))
    store.sessions.create(new("child", parent_session_id=sid("parent"), model_config={marker: "parent"}))
    assert raw(store, "SELECT kind FROM links WHERE session_id = 'child'") == [(kind,)]
    assert store.messages.read_transcript(sid("child"), TranscriptRead(include_lineage=True)) == ()
    removed = store.sessions.delete(sid("parent"), refuse_guarded=True, media_root="")
    assert set(removed) == ({"parent", "child"} if kind == "delegation" else {"parent"})
