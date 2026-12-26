"""Tests for agent.compaction.replay_cleanup — shared replay-tail sanitizers.

These functions were extracted from gateway/run.py so every resume surface
(messaging gateway AND TUI/WebUI gateway) strips poisoned tool-call tails the
same way. Regression coverage for #29086 (WebUI session permanently stuck
because the dangling tool-call tail was replayed on every resume).
"""

import pytest

from agent.compaction.replay_cleanup import (
    strip_dangling_tool_call_tail,
    sanitize_replay_history,
)


def _user(text):
    return {"role": "user", "content": text}


def _assistant_tc(name):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
        ],
    }


def _tool(content):
    return {"role": "tool", "tool_call_id": "c1", "content": content}










def test_mixed_dangling_batch_uses_truthful_per_call_wording():
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "read", "function": {"name": "read_file", "arguments": "{}"}},
            {"id": "write", "function": {"name": "write_file", "arguments": "{}"}},
        ],
    }
    out = strip_dangling_tool_call_tail([_user("hi"), assistant])

    read_result, write_result = out[-2:]
    assert read_result["effect_disposition"] == "none"
    assert "no effect" in read_result["content"].lower()
    assert "unknown" not in read_result["content"].lower()
    assert write_result["effect_disposition"] == "unknown"
    assert "unknown" in write_result["content"].lower()












def test_sanitize_replay_history_combines_both():
    # interrupted block is removed; a dangling read-only call is safe to erase
    history = [
        _user("first"),
        _assistant_tc("terminal"), _tool("[Command interrupted]"),
        _user("second"),
        _assistant_tc("read_file"),  # dangling
    ]
    out = sanitize_replay_history(history)
    assert out[:2] == [
        _user("first"),
        _assistant_tc("terminal"),
    ]
    assert out[2]["effect_disposition"] == "unknown"
    assert out[-1] == _user("second")


def test_sanitize_replay_history_noop_on_clean_history():
    history = [_user("hi"), {"role": "assistant", "content": "hello"}]
    assert sanitize_replay_history(history) == history




# --- Send/replay canonicalization parity (#105236 §6, salvage of #105308) ---

import copy
import json

from agent.compaction.replay_cleanup import canonicalize_replay_history
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.turn_context import build_api_messages
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.parametrize("order,adjacent", [
    (("c1", "c2"), False), (("c2", "c1"), False), (("c2", "c1", "c3", "c4"), False),
    (("c1", "c2", "c3"), True), (("c2", "c1", "c3"), True), (("c2", "c3", "c1"), True),
])
def test_resume_keeps_unknown_action_with_completed_sibling(tmp_path, order, adjacent):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s", "cli")
        batch = _assistant_tc("terminal")
        receipts = [{"role": "tool", "tool_call_id": key, "content": "receipt"}
                    for key in order if key in {"c2", "c3"}]
        batch["tool_calls"] = [dict(_assistant_tc("read_file" if key in {"c2", "c3"} else "terminal")["tool_calls"][0], id=key)
                               for key in order]
        prefix = [{"role": "assistant", "content": "checking"}] if adjacent else []
        seed_messages(db, "s", _user("start"), *prefix, batch, *receipts, _user("resume"))
        views = db.messages.read_resume_conversations("s")
        history = [row.as_openai_message() for row in views.model]
        results = {row["tool_call_id"]: row for row in history if row["role"] == "tool"}
        assert results["c2"]["content"] == "receipt"
        assert results["c1"]["effect_disposition"] == "unknown"
        assert "Inspect current state before retrying" in results["c1"]["content"]
        assert history[-1]["content"] == "resume"
        wire = _wire(_send(_SendAgent(), history))
        assert "UNKNOWN" in wire and "receipt" in wire and "_projected_orphan" not in wire
        assert tuple(row["tool_call_id"] for row in json.loads(wire) if row["role"] == "tool") == order
        assert len(views.display) == 3 + len(prefix) + len(receipts)
        assert db.messages.read_resume_conversations("s") == views
    finally:
        db.close()


@pytest.mark.parametrize("live", [None, "batch", "receipt"])
def test_adjacent_assistant_projects_only_persisted_batches(live):
    from session_rules.turns import repair_message_sequence

    batch = _assistant_tc("terminal")
    batch["tool_calls"].append(dict(batch["tool_calls"][0], id="c2"))
    receipt = _tool("done")
    batch["_db_persisted"] = live != "batch"
    receipt["_db_persisted"] = live != "receipt"
    rows = [{"role": "assistant", "content": "checking", "_db_persisted": True}, batch, receipt]
    repair_message_sequence(None, rows)
    assert not rows[0].get("_db_persisted")
    assert rows[1] is receipt
    assert [row["tool_call_id"] for row in rows[1:]] == (["c1"] if live else ["c1", "c2"])
    if not live:
        assert rows[2]["_projected_orphan"] and repair_message_sequence(None, rows) == 0


class _SendAgent:
    api_mode = "chat_completions"
    ephemeral_system_prompt = None
    _compression_warning = None
    _current_turn_timestamp = 10_000.0

    @staticmethod
    def _copy_reasoning_content_for_api(_source, _target):
        return None

    @staticmethod
    def _should_sanitize_tool_calls():
        return False


def _wire(messages):
    return json.dumps(ChatCompletionsTransport().convert_messages(list(messages)), sort_keys=True)


def _send(agent, history, idx=None):
    request, _ = build_api_messages(
        agent, history, current_turn_user_idx=len(history) - 1 if idx is None else idx,
        ext_prefetch_cache="", plugin_user_context="", active_system_prompt="",
    )
    return request


def test_send_wire_matches_replay_wire_after_db_round_trip(tmp_path):
    """The bytes a resumed session replays and the bytes the live send path emits for the
    same persisted prefix are identical through the real transport, sidecars applied; the
    durable transcript is untouched; rows appended by the CURRENT turn are never rewritten."""
    now = 10_000.0
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s1", "cli")
    seed_messages(db, "s1", {"role": "user", "content": "hello", "api_content": "hello [with memory]", "timestamp": now - 300})
    seed_messages(db, "s1", {"role": "assistant", "content": "hi", "timestamp": now - 299})
    seed_messages(db, "s1", {"role": "user", "content": "confirm reboot", "timestamp": now - 120})
    seed_messages(db, "s1", {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}], "timestamp": now - 119})
    seed_messages(db, "s1", {"role": "tool", "content": '{"output": "[execution interrupted — user stop]", "exit_code": -1}', "tool_call_id": "c1", "tool_name": "read_file", "timestamp": now - 118})
    # A successful result that merely QUOTES an interrupt marker is NOT replay debris.
    grep_hit = json.dumps({"output": "docs.txt:12: [execution interrupted — user stop]\nloop.py:4: [Command interrupted]", "exit_code": 0})
    doc_text = "how interrupts render:\n[Command interrupted]\n(the marker above is documentation)"
    seed_messages(db, "s1", {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c2", "type": "function", "function": {"name": "search_files", "arguments": "{}"}},
        {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}], "timestamp": now - 110})
    seed_messages(db, "s1", {"role": "tool", "content": grep_hit, "tool_call_id": "c2", "tool_name": "search_files", "timestamp": now - 109})
    seed_messages(db, "s1", {"role": "tool", "content": doc_text, "tool_call_id": "c3", "tool_name": "read_file", "timestamp": now - 108})
    persisted = conversation(db, "s1")
    db.close()
    assert persisted[0].get("api_content") == "hello [with memory]" and persisted[2].get("timestamp")

    # What every resume surface feeds the model, with the sidecar bytes the send path replays.
    replay = [{**m, "content": m.get("api_content") or m.get("content")}
              for m in canonicalize_replay_history(persisted, now=now)]
    live = copy.deepcopy(persisted) + [{"role": "user", "content": "now", "timestamp": now}]
    frozen = copy.deepcopy(live)
    request = _send(_SendAgent(), live)

    assert live == frozen
    assert _wire(request) == _wire(replay + [{"role": "user", "content": "now"}])
    assert "[with memory]" in request[0]["content"] and "EXPIRED" in request[2]["content"]
    assert [m["role"] for m in request] == ["user", "assistant", "user", "assistant", "tool", "tool", "user"]
    assert (request[4]["content"], request[5]["content"]) == (grep_hit, doc_text)

    # Rows this turn appended stay verbatim even when they look like replay debris.
    live += [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c4", "type": "function", "function": {"name": "search_files", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c4", "content": "[Command interrupted]"},
    ]
    request2 = _send(_SendAgent(), live, idx=len(persisted))
    assert _wire(request2[: len(request)]) == _wire(request)
    assert request2[-1]["content"] == "[Command interrupted]"


def test_confirmation_expiry_uses_frozen_admission_clock(monkeypatch):
    """Expiry is judged once per turn at admission (not the input's event stamp, not
    per-request wall time)."""
    from agent.turn_context import _reset_per_turn_agent_state

    agent = _SendAgent()
    agent._tool_guardrails = type("G", (), {"reset_for_turn": staticmethod(lambda: None)})()
    agent._memory_store = None
    agent.max_iterations = 4
    history = [
        {"role": "user", "content": "confirm reboot", "timestamp": 9_941.0},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "go", "timestamp": 10_000.0},  # platform event stamp: 59s old
    ]

    monkeypatch.setattr("agent.turn_context.time.time", lambda: 10_070.0)  # admitted 129s later
    _reset_per_turn_agent_state(agent)
    request = _send(agent, history)
    assert "EXPIRED" in request[0]["content"]
    assert _wire(request[:2]) == _wire(canonicalize_replay_history(history[:2], now=10_070.0))

    agent._current_turn_timestamp = 9_990.0  # admitted at 49s: fresh, and stays fresh...
    history += [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ready"}]
    monkeypatch.setattr("agent.turn_context.time.time", lambda: 10_500.0)  # ...however long the tools take
    assert _send(agent, history, idx=2)[0]["content"] == "confirm reboot"


def test_untrustworthy_confirmation_stamp_fails_closed():
    """A corrupt or future stamp on a dangerous confirmation cannot vouch for its age: the
    text and its sidecar expire. A missing stamp (legacy row) is still left alone."""
    for untrusted in ("nan", 96_400.0, 4_000_000_000.0):
        row = [{"role": "user", "content": "confirm reboot", "timestamp": untrusted, "api_content": "confirm reboot"}]
        out = canonicalize_replay_history(row, now=10_000.0)
        assert "EXPIRED" in out[0]["content"] and "api_content" not in out[0], untrusted
    assert canonicalize_replay_history([{"role": "user", "content": "confirm reboot"}], now=1e9)[0]["content"] == "confirm reboot"


@pytest.mark.parametrize("later_user", [False, True])
def test_resume_projects_unknown_for_zero_result_durable_side_effect_batch(tmp_path, later_user):
    """A crash after persisting a side-effecting tool call but before any tool result commits
    must not erase the call on SQLite resume: project UNKNOWN in model view while leaving display
    and durable rows untouched."""
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-zero", "cli")
        rows = [_user("push main"), _assistant_tc("terminal")]
        if later_user:
            rows.append(_user("did it push?"))
        seed_messages(db, "s-zero", *rows)
        views = db.messages.read_resume_conversations("s-zero")
        history = [row.as_openai_message() for row in views.model]
        tool_rows = [row for row in history if row.get("role") == "tool"]
        assert len(tool_rows) == 1
        assert tool_rows[0]["tool_call_id"] == "c1"
        assert tool_rows[0]["effect_disposition"] == "unknown"
        assert tool_rows[0]["_projected_orphan"] is True
        assert "Inspect current state before retrying" in tool_rows[0]["content"]
        assert len(views.display) == len(rows)
        assert db.messages.read_resume_conversations("s-zero") == views
        # Synthetic notice is replay-only: raw stored rows contain no tool result.
        assert [r.role for r in db.messages.read_conversation("s-zero")] == [r["role"] for r in rows]
        wire = _wire(_send(_SendAgent(), history))
        assert "UNKNOWN" in wire and "_projected_orphan" not in wire
    finally:
        db.close()


def test_zero_result_durable_batch_controls():
    """Read-only zero-result batches prune cleanly; mixed batches keep only the side-effecting
    call with UNKNOWN; non-store-read callers (default store_read=False) never synthesize UNKNOWN
    for zero-result batches."""
    from session_rules.turns import repair_message_sequence

    ro_rows = [_user("read"), {**_assistant_tc("read_file"), "_db_persisted": True}]
    repair_message_sequence(None, ro_rows, store_read=True)
    assert [row["role"] for row in ro_rows] == ["user"]

    mixed = _assistant_tc("terminal")
    mixed["tool_calls"].append(dict(_assistant_tc("read_file")["tool_calls"][0], id="c2"))
    mixed["_db_persisted"] = True
    mixed_rows = [_user("push and read"), mixed]
    repair_message_sequence(None, mixed_rows, store_read=True)
    assert [tc["id"] for tc in mixed_rows[1]["tool_calls"]] == ["c1"]
    assert [row["tool_call_id"] for row in mixed_rows if row["role"] == "tool"] == ["c1"]
    assert repair_message_sequence(None, mixed_rows, store_read=True) == 0

    non_store_rows = [_user("push"), {**_assistant_tc("terminal"), "_db_persisted": True}]
    repair_message_sequence(None, non_store_rows)
    assert not any(row.get("role") == "tool" for row in non_store_rows)


@pytest.mark.parametrize("result_order", [("c1", "c2"), ("c2", "c1")])
def test_split_consecutive_assistants_keep_real_receipts_on_store_read(tmp_path, result_order):
    """A side-effecting call on assistant 1 followed by assistant 2 whose combined tool run
    contains real receipts must merge and keep both real receipts — never project UNKNOWN."""
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-split", "cli")
        a1 = _assistant_tc("terminal")
        a2 = _assistant_tc("read_file")
        a2["tool_calls"][0]["id"] = "c2"
        receipts = [{"role": "tool", "tool_call_id": cid, "content": f"real {cid}"} for cid in result_order]
        seed_messages(db, "s-split", _user("push and read"), a1, a2, *receipts)
        views = db.messages.read_resume_conversations("s-split")
        history = [row.as_openai_message() for row in views.model]
        tool_rows = [row for row in history if row.get("role") == "tool"]
        assert [(r["tool_call_id"], r["content"]) for r in tool_rows] == [("c1", "real c1"), ("c2", "real c2")]
        assert not any(r.get("_projected_orphan") for r in tool_rows)
    finally:
        db.close()


def test_projected_notice_never_absorbs_dropped_durable_row_coverage():
    """A durable row dropped immediately after a projected UNKNOWN notice must retire onto a
    genuine durable survivor so compaction coverage keeps its row id."""
    from agent.compaction.conversation_compression_archive import held_archive_coverage
    from session_rules.turns import repair_message_sequence

    # Case 1: consecutive assistants [write W, read R, user] -> R merges into W (row 2 absorbed on row 1).
    consec = [
        {"role": "assistant", "content": "", "tool_calls": _assistant_tc("terminal")["tool_calls"],
         "_db_persisted": True, "_row_id": 1},
        {"role": "assistant", "content": "", "tool_calls": [dict(_assistant_tc("read_file")["tool_calls"][0], id="c2")],
         "_db_persisted": True, "_row_id": 2},
        {"role": "user", "content": "next", "_db_persisted": True, "_row_id": 3},
    ]
    repair_message_sequence(None, consec, store_read=True)
    covered, _ = held_archive_coverage(consec)
    assert set(covered) == {1, 2, 3}
    assert any(m.get("_projected_orphan") for m in consec)

    # Case 2: partial batch where a stray tool row sits right after the projected notice.
    stray = [
        {"role": "assistant", "content": "", "tool_calls": [
            dict(_assistant_tc("read_file")["tool_calls"][0], id="c1"),
            dict(_assistant_tc("terminal")["tool_calls"][0], id="c2"),
        ], "_db_persisted": True, "_row_id": 1},
        {"role": "tool", "tool_call_id": "c1", "content": "ok", "_db_persisted": True, "_row_id": 2},
        {"role": "tool", "tool_call_id": "stray_other", "content": "orphan", "_db_persisted": True, "_row_id": 3},
        {"role": "user", "content": "next", "_db_persisted": True, "_row_id": 4},
    ]
    repair_message_sequence(None, stray, store_read=True)
    covered2, _ = held_archive_coverage(stray)
    assert set(covered2) == {1, 2, 3, 4}


def test_projected_orphan_never_persists_via_rewrite_transcript(tmp_path, monkeypatch):
    """Transcript replacement (e.g. gateway /retry) must strip replay-only projected notices
    so they never become durable tool rows without the _projected_orphan marker."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from session_rules.recovery import DANGLING_NOTICES

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    try:
        db = open_persistence(profile_scope(home=tmp_path))
        try:
            seed_session(db, "s-rep", "cli")
            seed_messages(db, "s-rep", _user("push"), _assistant_tc("terminal"))
        finally:
            db.close()
        repaired = store.load_transcript("s-rep")
        assert any(m.get("_projected_orphan") for m in repaired)
        assert store.rewrite_transcript("s-rep", repaired)
        raw = store.load_transcript("s-rep", repair_alternation=False)
        assert not any(m.get("role") == "tool" and DANGLING_NOTICES[0] in str(m.get("content", "")) for m in raw)
    finally:
        store.close_all_db_handles()


@pytest.mark.parametrize("call_row", [0, 1], ids=["head-call", "middle-call"])
@pytest.mark.parametrize("reason", ["verification_required", "verify_hook_continue"])
def test_provisional_middle_row_keeps_calls_of_nonprovisional_run(call_row, reason):
    from session_rules.turns import repair_message_sequence

    assistants = [
        {"role": "assistant", "content": text, "_db_persisted": True}
        for text in ("working", "verifying", "done")
    ]
    assistants[1]["finish_reason"] = reason
    assistants[call_row]["tool_calls"] = _assistant_tc("terminal")["tool_calls"]
    rows = [_user("push"), *assistants]
    repair_message_sequence(None, rows, store_read=True)
    tool_rows = [r for r in rows if r.get("role") == "tool"]
    assert len(tool_rows) == 1 and tool_rows[0]["tool_call_id"] == "c1" and tool_rows[0]["_projected_orphan"] is True


def test_sqlite_resume_projects_unknown_when_only_unrelated_stray_tool_result_follows(tmp_path):
    """A durable side-effecting call followed only by an unrelated stray tool row has zero
    matching receipts: store-read resume must project UNKNOWN (leaving raw SQLite untouched),
    while non-store-read repair preserves the stricter partial-batch evidence gate."""
    from session_rules.recovery import DANGLING_NOTICES
    from session_rules.turns import repair_message_sequence

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-stray-only", "cli")
        seed_messages(
            db, "s-stray-only",
            _user("push"),
            _assistant_tc("terminal"),
            {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated"},
            _user("status?"),
        )
        views = db.messages.read_resume_conversations("s-stray-only")
        raw = db.messages.read_conversation("s-stray-only")
    finally:
        db.close()

    history = [row.as_openai_message() for row in views.model]
    tool_rows = [m for m in history if m.get("role") == "tool"]
    assert len(tool_rows) == 1
    assert tool_rows[0]["tool_call_id"] == "c1"
    assert DANGLING_NOTICES[0] in tool_rows[0]["content"]
    assert tool_rows[0]["_projected_orphan"] is True
    assert [m.role for m in raw] == ["user", "assistant", "tool", "user"]
    assert raw[2].tool_call_id == "stray_other"

    # Non-store-read control: an unrelated stray result is still not partial-batch evidence.
    live = [
        _user("push"),
        {**_assistant_tc("terminal"), "_db_persisted": True},
        {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated", "_db_persisted": True},
        _user("status?"),
    ]
    repair_message_sequence(None, live)
    assert not any(m.get("_projected_orphan") for m in live)
    assert not any(m.get("role") == "tool" for m in live)


@pytest.mark.asyncio
async def test_authority_retry_active_replace_never_persists_projected_orphan(tmp_path, monkeypatch):
    """Authority-backed transactional /retry (ActiveReplace) must strip replay-only projected
    UNKNOWN notices while preserving pinned active IDs and genuine durable receipts."""
    from types import SimpleNamespace
    from gateway import session_retry_admission as retry_admission
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import MessageEvent, MessageType
    from gateway.session import SessionSource, SessionStore
    from gateway.slash_commands_session import GatewaySessionCommandsMixin
    from session_rules.recovery import DANGLING_NOTICES
    from session_rules.turns import history_before_user_originated_turn

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    try:
        db = store.persistence
        epoch = db.runtime.begin_epoch(instance_id="retry-test")
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1")

        async def _run_retry(sid: str, *seed_rows):
            seed_session(db, sid, "cli")
            seed_messages(db, sid, *seed_rows)
            pinned = db.messages.active_message_ids(sid)
            history = store.load_transcript(sid)
            truncated, _ = history_before_user_originated_turn(history, len(history) - 1)
            entry = SimpleNamespace(session_id=sid, last_prompt_tokens=99)

            class _Runner(GatewaySessionCommandsMixin):
                session_store = store

                def _record_model_friction(self, *args, **kwargs):
                    pass

                async def _handle_message(self, turn):
                    rw = retry_admission.take(turn, db)
                    assert rw is not None
                    db.admissions.admit(
                        epoch=epoch,
                        principal_id="u1",
                        session_id=sid,
                        request_id=f"req-{sid}",
                        payload={"text": turn.text},
                        rewrite=rw.rewrite,
                    )
                    rw.applied = True
                    return "ok"

            ev = MessageEvent(text="/retry", message_type=MessageType.TEXT, source=source)
            authority = SimpleNamespace(persistence=db)
            assert await _Runner()._retry_in_admission(ev, entry, authority, pinned, truncated, "status?", False) == "ok"

        await _run_retry(
            "s-retry-auth",
            _user("push"),
            _assistant_tc("terminal"),
            {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated"},
            _user("status?"),
        )
        await _run_retry(
            "s-retry-real",
            _user("push"),
            _assistant_tc("terminal"),
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            _user("status?"),
        )
    finally:
        store.close_all_db_handles()

    reopened = open_persistence(profile_scope(home=tmp_path))
    try:
        raw_auth = reopened.messages.read_conversation("s-retry-auth")
        assert not any(m.role == "tool" and DANGLING_NOTICES[0] in str(m.content or "") for m in raw_auth)
        model_auth = [r.as_openai_message() for r in reopened.messages.read_resume_conversations("s-retry-auth").model]
        tool_auth = [m for m in model_auth if m.get("role") == "tool"]
        assert len(tool_auth) == 1 and tool_auth[0]["tool_call_id"] == "c1" and tool_auth[0]["_projected_orphan"] is True

        # Control: genuine durable receipt survives transactional /retry intact.
        raw_real = reopened.messages.read_conversation("s-retry-real")
        assert [(m.role, m.tool_call_id, m.content) for m in raw_real] == [
            ("user", None, "push"),
            ("assistant", None, ""),
            ("tool", "c1", "ok"),
        ]
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_api_server_session_continuation_projects_unknown_for_stray_only_batch(tmp_path):
    """API-server model-facing session restoration must request alternation repair so a
    stray-only durable side-effecting batch projects UNKNOWN instead of being erased."""
    from gateway.platforms.api_server import APIServerAdapter
    from session_rules.recovery import DANGLING_NOTICES

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-api-stray", "api_server")
        seed_messages(
            db, "s-api-stray",
            _user("push"),
            _assistant_tc("terminal"),
            {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated"},
            _user("status?"),
        )
        adapter = APIServerAdapter.__new__(APIServerAdapter)
        adapter._ensure_store_async = lambda: _async_return(db)
        adapter._store_beside = lambda db: db
        history = await adapter._conversation_history_for_session("s-api-stray")
        raw = db.messages.read_conversation("s-api-stray")
    finally:
        db.close()

    tool_rows = [m for m in history if m.get("role") == "tool"]
    assert len(tool_rows) == 1
    assert tool_rows[0]["tool_call_id"] == "c1"
    assert DANGLING_NOTICES[0] in tool_rows[0]["content"]
    assert tool_rows[0]["_projected_orphan"] is True
    assert [m.role for m in raw] == ["user", "assistant", "tool", "user"]
    assert raw[2].tool_call_id == "stray_other"


async def _async_return(value):
    return value


@pytest.mark.parametrize("extra_row", [None, {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated"}],
                         ids=["zero-result", "stray-only"])
def test_kanban_stored_conversation_projects_unknown_on_both_store_branches(tmp_path, extra_row):
    """Kanban / managed-worker model-facing restoration must request alternation repair on both
    the persistence-interface and _session_db branches."""
    from types import SimpleNamespace
    from gateway.session_kanban import _stored_conversation
    from session_rules.recovery import DANGLING_NOTICES

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-kb", "cli")
        rows = [_user("push"), _assistant_tc("terminal")]
        if extra_row is not None:
            rows.append(extra_row)
        rows.append(_user("status?"))
        seed_messages(db, "s-kb", *rows)

        # Persistence-interface branch (agent_interface(agent) returns db).
        via_iface = _stored_conversation(SimpleNamespace(session_id="s-kb", persistence=db, _session_db=object()))
        iface_tools = [m for m in via_iface if m.get("role") == "tool"]
        assert len(iface_tools) == 1 and iface_tools[0]["tool_call_id"] == "c1"
        assert DANGLING_NOTICES[0] in iface_tools[0]["content"] and iface_tools[0]["_projected_orphan"] is True

        # Managed-worker _session_db branch: assert repair_alternation=True is passed.
        seen_kwargs = {}

        class _WorkerStore:
            def get_messages_as_conversation(self, sid, **kwargs):
                seen_kwargs.update(kwargs)
                return via_iface

        via_worker = _stored_conversation(SimpleNamespace(session_id="s-kb", persistence=None, _session_db=_WorkerStore()))
        assert seen_kwargs.get("repair_alternation") is True
        assert via_worker == via_iface
    finally:
        db.close()


@pytest.mark.asyncio
async def test_gateway_branch_never_persists_projected_orphan(tmp_path, monkeypatch):
    """Gateway /branch must strip replay-only projected UNKNOWN notices when copying history
    into the child session while preserving genuine durable receipts."""
    from types import SimpleNamespace
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import MessageEvent, MessageType
    from gateway.session import SessionSource, SessionStore
    from gateway.slash_commands_session import GatewaySessionCommandsMixin
    from session_rules.recovery import DANGLING_NOTICES

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    try:
        db = store.persistence
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1")
        entry = store.get_or_create_session(source)
        seed_messages(db, entry.session_id, _user("push"), _assistant_tc("terminal"), _user("status?"))
        assert any(m.get("_projected_orphan") for m in store.load_transcript(entry.session_id))

        switched: list[str] = []

        class _Runner(GatewaySessionCommandsMixin):
            session_store = store
            persistence = db
            config = {}
            async_session_store = SimpleNamespace(
                get_or_create_session=lambda src: _async_return(entry),
                load_transcript=lambda sid: _async_return(store.load_transcript(sid)),
                switch_session=lambda key, sid: _async_return(switched.append(sid) or SimpleNamespace(session_id=sid)),
            )

            def _session_key_for_source(self, _src):
                return "k1"

            def _telegram_topic_publication(self, _src):
                from contextlib import nullcontext
                return nullcontext()

            async def _follow_telegram_topic_switch(self, *args, **kwargs):
                pass

            def _clear_session_boundary_security_state(self, _key):
                pass

            def _evict_cached_agent(self, _key):
                pass

            async def _rename_telegram_topic_after_switch(self, *args, **kwargs):
                pass

        ev = MessageEvent(text="/branch --here child", message_type=MessageType.TEXT, source=source)
        await _Runner()._handle_branch_command(ev)
        assert len(switched) == 1
        raw_child = db.messages.read_conversation(switched[0])
        assert not any(m.role == "tool" and DANGLING_NOTICES[0] in str(m.content or "") for m in raw_child)
    finally:
        store.close_all_db_handles()


@pytest.mark.parametrize("later_user", [False, True], ids=["tail", "with-later-user"])
def test_codex_native_sidecar_durable_batch_projects_unknown_and_never_persists(tmp_path, monkeypatch, later_user):
    """Codex native-sidecar assistants (carrying codex_reasoning_items) stay exempt from
    consecutive-assistant merging, but still project replay-only UNKNOWN for missing side-effecting
    receipts on store read and never persist the synthetic notice through rewrite_transcript."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from session_rules.recovery import DANGLING_NOTICES

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    try:
        db = store.persistence
        seed_session(db, "s-codex", "cli")
        codex_call = {
            **_assistant_tc("terminal"),
            "codex_reasoning_items": [{"type": "reasoning", "id": "rs_1", "summary": []}],
        }
        rows = [_user("push"), codex_call]
        if later_user:
            rows.append(_user("status?"))
        seed_messages(db, "s-codex", *rows)

        repaired = store.load_transcript("s-codex")
        tool_rows = [m for m in repaired if m.get("role") == "tool"]
        assert len(tool_rows) == 1
        assert tool_rows[0]["tool_call_id"] == "c1"
        assert DANGLING_NOTICES[0] in tool_rows[0]["content"]
        assert tool_rows[0]["_projected_orphan"] is True
        assistant_rows = [m for m in repaired if m.get("role") == "assistant"]
        assert len(assistant_rows) == 1 and assistant_rows[0].get("codex_reasoning_items")

        assert store.rewrite_transcript("s-codex", repaired)
        raw = store.load_transcript("s-codex", repair_alternation=False)
        assert not any(m.get("role") == "tool" and DANGLING_NOTICES[0] in str(m.get("content", "")) for m in raw)
    finally:
        store.close_all_db_handles()

    # Fallback strip_dangling_tool_call_tail notices also carry _projected_orphan=True.
    recovered = strip_dangling_tool_call_tail([_user("push"), _assistant_tc("terminal")])
    assert recovered[-1]["role"] == "tool" and recovered[-1]["_projected_orphan"] is True


@pytest.mark.asyncio
async def test_api_server_retry_adoption_read_preserves_unmerged_trailing_user_row(tmp_path):
    """Policy-gated retry adoption (resume_unanswered_turn=True) must read unrepaired history
    (repair_alternation=False) so consecutive durable user rows are not merged before adoption."""
    from gateway.platforms.api_server import APIServerAdapter

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-api-retry", "api_server")
        seed_messages(db, "s-api-retry", _user("prior"), _user("retry me"))
        adapter = APIServerAdapter.__new__(APIServerAdapter)
        adapter._ensure_store_async = lambda: _async_return(db)
        adapter._store_beside = lambda db: db
        raw_for_adoption = await adapter._conversation_history_for_session("s-api-retry", repair_alternation=False)
        repaired_for_model = await adapter._conversation_history_for_session("s-api-retry")
    finally:
        db.close()

    assert [m["content"] for m in raw_for_adoption] == ["prior", "retry me"]
    assert len(repaired_for_model) == 1 and "retry me" in repaired_for_model[0]["content"]


def test_lease_adoption_preserves_earlier_unknown_after_trailing_user_adoption(tmp_path):
    """After raw trailing-user adoption succeeds in turn_facade_lease, the remaining durable
    historical prefix must still receive store-read UNKNOWN projection for earlier stray-only
    side-effecting batches."""
    import threading
    from types import SimpleNamespace
    from agent.turn_facade_lease import admit_durable_turn_lease
    from session_rules.recovery import DANGLING_NOTICES

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-adopt-hist", "api_server")
        seed_messages(
            db, "s-adopt-hist",
            _user("push"),
            _assistant_tc("terminal"),
            {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated"},
            _user("prior"),
            _user("retry me"),
        )
        raw = [m.as_openai_message() for m in db.messages.read_conversation("s-adopt-hist")]
        lock = threading.Lock()
        agent = SimpleNamespace(
            session_id="s-adopt-hist",
            persistence=db,
            _session_db=object(),
            _persist_disabled=False,
            _active_turn_lease=None,
            _session_db_created=True,
            _adopted_turn=[raw[-1]],
            _pending_cli_user_message=raw[-1],
            _session_db_persisted_count=0,
            _interrupt_requested=False,
            _liveness_activity_lock=lambda: lock,
        )
        admission = admit_durable_turn_lease(
            agent,
            session_id="s-adopt-hist",
            relay_turn_id="t1",
            task_context={"platform": "api_server", "session_id": "s-adopt-hist"},
            conversation_history=raw,
        )
        try:
            assert admission.early_result is None
            prefix = admission.conversation_history
            assert prefix is not None
            tool_rows = [m for m in prefix if m.get("role") == "tool"]
            assert len(tool_rows) == 1
            assert tool_rows[0]["tool_call_id"] == "c1"
            assert DANGLING_NOTICES[0] in tool_rows[0]["content"]
            assert tool_rows[0]["_projected_orphan"] is True
            assert prefix[-1]["role"] == "user" and prefix[-1]["content"] == "prior"
        finally:
            if admission.lease is not None:
                admission.lease.release()
    finally:
        db.close()


def test_authority_retry_with_completed_tool_suffix_still_projects_earlier_unknown(tmp_path):
    """When an authority-backed retry skips adoption because the failed attempt ended with
    completed tool work, store-read repair must still project UNKNOWN for earlier stray-only
    side-effecting batches while preserving the completed tool suffix."""
    from typing import Any, cast
    from types import SimpleNamespace
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_api_turn import api_execution
    from session_rules.recovery import DANGLING_NOTICES

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-auth-suffix", "api_server")
        c2_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        }
        seed_messages(
            db, "s-auth-suffix",
            _user("push"),
            _assistant_tc("terminal"),
            {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated"},
            _user("retry me"),
            c2_call,
            {"role": "tool", "tool_call_id": "c2", "content": "ok"},
        )
        raw = [m.as_openai_message() for m in db.messages.read_conversation("s-auth-suffix")]
    finally:
        db.close()

    runner = TurnRunner.__new__(TurnRunner)
    runner._ctx = cast(Any, SimpleNamespace())
    agent = SimpleNamespace(_adopted_turn=None, _pending_cli_user_message=None)
    token = api_execution.set({"history": raw, "resume_unanswered": True, "content": "retry me"})
    try:
        history, _, _ = runner._load_turn_history(agent, reused_cached_agent=False)
    finally:
        api_execution.reset(token)

    tool_rows = [m for m in history if m.get("role") == "tool"]
    assert len(tool_rows) == 2
    assert tool_rows[0]["tool_call_id"] == "c1" and tool_rows[0]["_projected_orphan"] is True
    assert DANGLING_NOTICES[0] in tool_rows[0]["content"]
    assert tool_rows[1]["tool_call_id"] == "c2" and tool_rows[1]["content"] == "ok"
    assert not tool_rows[1].get("_projected_orphan")


@pytest.mark.parametrize("with_c2_receipt", [True, False], ids=["completed-suffix", "unanswered-suffix"])
@pytest.mark.asyncio
async def test_direct_api_retry_preserves_tool_suffix_and_earlier_unknown(tmp_path, with_c2_receipt):
    """Direct API-server retry must mirror TurnRunner: skip adoption when the failed attempt
    ended with a tool suffix (completed or unanswered), preserving c2 and projecting UNKNOWN
    for earlier stray-only side-effecting batches."""
    from types import SimpleNamespace
    from gateway.platforms.api_server import APIServerAdapter
    from session_rules.recovery import DANGLING_NOTICES

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-direct-suffix", "api_server")
        c2_call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        }
        rows = [
            _user("push"),
            _assistant_tc("terminal"),
            {"role": "tool", "tool_call_id": "stray_other", "content": "unrelated"},
            _user("retry me"),
            c2_call,
        ]
        if with_c2_receipt:
            rows.append({"role": "tool", "tool_call_id": "c2", "content": "ok"})
        seed_messages(db, "s-direct-suffix", *rows)
        adapter = APIServerAdapter.__new__(APIServerAdapter)
        adapter._ensure_store_async = lambda: _async_return(db)
        adapter._store_beside = lambda db: db
        history = await adapter._conversation_history_for_session("s-direct-suffix", repair_alternation=False)
    finally:
        db.close()

    # Exercise the shared direct API-server / TurnRunner resume_unanswered_history helper.
    from agent.session_persistence import resume_unanswered_history
    agent = SimpleNamespace(_adopted_turn=None, _pending_cli_user_message=None)
    resume_unanswered_history(history, "retry me", agent)

    assert agent._adopted_turn is None
    tool_rows = [m for m in history if m.get("role") == "tool"]
    assert len(tool_rows) == 2
    assert tool_rows[0]["tool_call_id"] == "c1" and tool_rows[0]["_projected_orphan"] is True
    assert DANGLING_NOTICES[0] in tool_rows[0]["content"]
    if with_c2_receipt:
        assert tool_rows[1]["tool_call_id"] == "c2" and tool_rows[1]["content"] == "ok"
        assert not tool_rows[1].get("_projected_orphan")
    else:
        assert tool_rows[1]["tool_call_id"] == "c2" and tool_rows[1]["_projected_orphan"] is True
        assert DANGLING_NOTICES[0] in tool_rows[1]["content"]


def test_lease_admission_reloads_when_caller_history_carries_projected_orphan(tmp_path):
    """If a caller read history while another turn was mid-batch (so store-read repair
    projected UNKNOWN) and that turn committed the real result before this turn acquired the
    lease immediately, admission must reload fresh history and replace the stale UNKNOWN."""
    import threading
    from types import SimpleNamespace
    from agent.turn_facade_lease import admit_durable_turn_lease
    from persistence.conversation.messages import ConversationRequest
    from session_rules.recovery import is_projected_orphan

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-stale-unknown", "cli")
        seed_messages(db, "s-stale-unknown", _user("go"), _assistant_tc("terminal"))
        # Read while the real result has not landed yet -> projected UNKNOWN notice.
        during = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-stale-unknown", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        assert any(is_projected_orphan(m) for m in during)
        # Other turn commits the real result and releases the lease.
        seed_messages(db, "s-stale-unknown", {"role": "tool", "tool_call_id": "c1", "content": "success"})
        lock = threading.Lock()
        agent = SimpleNamespace(
            session_id="s-stale-unknown",
            persistence=db,
            _session_db=object(),
            _persist_disabled=False,
            _active_turn_lease=None,
            _session_db_created=True,
            _adopted_turn=None,
            _pending_cli_user_message=None,
            _session_db_persisted_count=0,
            _interrupt_requested=False,
            _liveness_activity_lock=lambda: lock,
        )
        admission = admit_durable_turn_lease(
            agent,
            session_id="s-stale-unknown",
            relay_turn_id="t-next",
            task_context={"platform": "cli", "session_id": "s-stale-unknown"},
            conversation_history=during,
        )
        try:
            assert admission.early_result is None
            admitted = admission.conversation_history
            assert admitted is not None
            tool_rows = [m for m in admitted if m.get("role") == "tool"]
            assert len(tool_rows) == 1
            assert tool_rows[0]["content"] == "success"
            assert not is_projected_orphan(tool_rows[0])
        finally:
            if admission.lease is not None:
                admission.lease.release()
    finally:
        db.close()


def test_projected_orphan_warning_is_not_treated_as_pending_tool_output():
    """TurnRunner must not prepend the 'pending tool outputs from an interrupted turn' note
    when the trailing tool row is a replay-only _projected_orphan UNKNOWN warning."""
    from types import SimpleNamespace
    from typing import Any, cast
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    from session_rules.recovery import DANGLING_NOTICES

    def _run_note(tail_row):
        ctx = TurnContext(
            message="FOLLOW_UP",
            session_id="s-warn",
            session_key="k-warn",
            history=[_user("ASK"), _assistant_tc("terminal"), tail_row],
        )
        runner = TurnRunner.__new__(TurnRunner)
        runner._ctx = ctx
        runner._live_resume_history = None
        runner._runner = cast(Any, SimpleNamespace(session_store=SimpleNamespace(_entries={})))
        runner._prepend_pending_note = cast(Any, lambda attr: None)
        runner._prepare_turn_message(ctx.history)
        return ctx.message

    warning_tail = {
        "role": "tool", "tool_call_id": "c1", "content": DANGLING_NOTICES[0], "_projected_orphan": True,
    }
    real_tail = {"role": "tool", "tool_call_id": "c1", "content": "real tool output"}
    assert _run_note(warning_tail) == "FOLLOW_UP"
    assert "pending tool outputs from an interrupted turn" in _run_note(real_tail)
    # Partial batch [real c1, projected UNKNOWN c2] STILL has an unanswered real tool output.
    ctx_partial = TurnContext(
        message="FOLLOW_UP",
        session_id="s-warn",
        session_key="k-warn",
        history=[_user("ASK"), _assistant_tc("terminal"), real_tail, {**warning_tail, "tool_call_id": "c2"}],
    )
    runner = TurnRunner.__new__(TurnRunner)
    runner._ctx = ctx_partial
    runner._live_resume_history = None
    runner._runner = cast(Any, SimpleNamespace(session_store=SimpleNamespace(_entries={})))
    runner._prepend_pending_note = cast(Any, lambda attr: None)
    runner._prepare_turn_message(ctx_partial.history)
    assert "pending tool outputs from an interrupted turn" in ctx_partial.message


def test_tui_truncate_history_for_submit_never_persists_projected_orphan(tmp_path, monkeypatch):
    """TUI prompt.submit history truncation must strip replay-only _projected_orphan notices
    before persisting the truncated transcript to SQLite."""
    from typing import Any, cast
    import tui_gateway.server as tui_srv
    from persistence.conversation.messages import ConversationRequest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-tui-trunc", "cli")
        seed_messages(
            db, "s-tui-trunc",
            _user("first"),
            _assistant_tc("terminal"),
            _user("second"),
            {"role": "assistant", "content": "done"},
        )
        repaired = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-tui-trunc", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        assert any(m.get("_projected_orphan") for m in repaired)
        session = {"session_key": "s-tui-trunc", "history": repaired}
        second_user_row_id = next(m["_row_id"] for m in repaired if m.get("role") == "user" and m.get("content") == "second")
        err, _fields = cast(Any, tui_srv)._truncate_history_for_submit(
            "req-1", "s-tui-trunc", session,
            {"truncate_before_row_id": second_user_row_id, "confirm_truncate": True}, None,
        )
        assert err is None
        stored = [m.as_openai_message() for m in db.messages.read_conversation("s-tui-trunc")]
        assert [m["role"] for m in stored] == ["user", "assistant"]
        assert not any(m.get("role") == "tool" for m in stored)
    finally:
        db.close()


def test_lease_admission_preserves_gateway_observed_chatter_isolation_with_historical_orphan(tmp_path):
    """An uncontended lease admission whose history carries a historical projected UNKNOWN
    (or an unresolved trailing UNKNOWN) must not clobber gateway's observed-chatter projection
    by replacing conversation_history with unfiltered SQLite rows."""
    import threading
    from types import SimpleNamespace
    from agent.turn_facade_lease import admit_durable_turn_lease
    from persistence.conversation.messages import ConversationRequest

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s-tg-obs", "telegram")
        seed_messages(
            db, "s-tg-obs",
            _user("ask"),
            _assistant_tc("terminal"),
            {"role": "user", "content": "passive group chatter", "observed": True},
        )
        # Gateway strips observed=True passive chatter into API-only context before invoking agent.
        raw_repaired = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-tg-obs", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        gateway_projected = [m for m in raw_repaired if not m.get("observed")]
        assert not any("passive group chatter" in str(m.get("content", "")) for m in gateway_projected)
        lock = threading.Lock()
        agent = SimpleNamespace(
            session_id="s-tg-obs",
            persistence=db,
            _session_db=object(),
            _persist_disabled=False,
            _active_turn_lease=None,
            _session_db_created=True,
            _adopted_turn=None,
            _pending_cli_user_message=None,
            _session_db_persisted_count=0,
            _interrupt_requested=False,
            _liveness_activity_lock=lambda: lock,
        )
        admission = admit_durable_turn_lease(
            agent,
            session_id="s-tg-obs",
            relay_turn_id="t-obs",
            task_context={"platform": "telegram", "session_id": "s-tg-obs"},
            conversation_history=gateway_projected,
        )
        try:
            assert admission.early_result is None
            admitted = admission.conversation_history
            assert admitted is not None
            assert not any("passive group chatter" in str(m.get("content", "")) for m in admitted)
            assert any(m.get("_projected_orphan") for m in admitted)
        finally:
            if admission.lease is not None:
                admission.lease.release()
    finally:
        db.close()


def test_lease_admission_reused_id_and_equivalent_wire_id_tail_refresh(tmp_path):
    """Uncontended lease tail refresh must (1) never overwrite a trailing UNKNOWN with an
    earlier round's receipt that reused the same tool_call_id, and (2) resolve a late receipt
    whose wire ID is an equivalent Responses composite ID (call_write vs call_write|fc_item)."""
    import threading
    from types import SimpleNamespace
    from agent.turn_facade_lease import admit_durable_turn_lease
    from persistence.conversation.messages import ConversationRequest
    from session_rules.recovery import is_projected_orphan

    def _admit(db, sid, history):
        lock = threading.Lock()
        agent = SimpleNamespace(
            session_id=sid, persistence=db, _session_db=object(), _persist_disabled=False,
            _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
            _pending_cli_user_message=None, _session_db_persisted_count=0,
            _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
        )
        return admit_durable_turn_lease(
            agent, session_id=sid, relay_turn_id="t-ref",
            task_context={"platform": "cli", "session_id": sid}, conversation_history=history,
        )

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        # 1. Reused tool_call_id across two rounds: earlier read_file receipt must NOT resolve later write_file.
        seed_session(db, "s-reused", "cli")
        read_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_write", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
        write_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_write", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
        seed_messages(
            db, "s-reused",
            _user("do it"),
            read_call,
            {"role": "tool", "tool_call_id": "call_write", "content": "read data"},
            write_call,
        )
        reused_hist = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-reused", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        adm1 = _admit(db, "s-reused", reused_hist)
        try:
            assert adm1.early_result is None and adm1.conversation_history is not None
            assert is_projected_orphan(adm1.conversation_history[-1])
        finally:
            if adm1.lease is not None:
                adm1.lease.release()

        # 2. Equivalent Responses wire IDs (call_write|fc_item AND item-only fc_item) MUST resolve late receipts,
        # including when the previous turn also committed its final assistant reply before admission.
        for sid, receipt_id, trailing_reply in [
            ("s-wire-composite", "call_write|fc_item", None),
            ("s-wire-item", "fc_item", None),
            ("s-completed-reply", "call_write", {"role": "assistant", "content": "done"}),
        ]:
            seed_session(db, sid, "cli")
            wire_call = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_write", "call_id": "call_write", "response_item_id": "fc_item",
                 "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
            seed_messages(db, sid, _user("save it"), wire_call)
            wire_hist = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=True),
                )
            ]
            assert is_projected_orphan(wire_hist[-1])
            late_rows = [{"role": "tool", "tool_call_id": receipt_id, "content": "saved"}]
            if trailing_reply is not None:
                late_rows.append(trailing_reply)
            seed_messages(db, sid, *late_rows)
            adm = _admit(db, sid, wire_hist)
            try:
                assert adm.early_result is None and adm.conversation_history is not None
                assert not is_projected_orphan(adm.conversation_history[-1])
                assert adm.conversation_history[-1]["content"] == "saved"
            finally:
                if adm.lease is not None:
                    adm.lease.release()

        # 3. Ambiguous cross-call composite receipt (call_a|fc_b) must NOT resolve either UNKNOWN warning.
        from agent.turn_facade_lease import _refresh_resolved_tail_orphans
        owner_two = {
            "role": "assistant", "content": "", "_row_id": 10,
            "tool_calls": [
                {"id": "call_a", "call_id": "call_a", "response_item_id": "fc_a",
                 "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
                {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
                 "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            ],
        }
        stale_two = [
            owner_two,
            {"role": "tool", "tool_call_id": "call_a", "content": "UNKNOWN", "_projected_orphan": True},
            {"role": "tool", "tool_call_id": "call_b", "content": "UNKNOWN", "_projected_orphan": True},
        ]
        ambiguous_reloaded = [owner_two, {"role": "tool", "tool_call_id": "call_a|fc_b", "content": "ambiguous"}]
        assert _refresh_resolved_tail_orphans(stale_two, ambiguous_reloaded) is None

        # 4. Mixed write+read batch: store-read repair prunes unanswered read_file(call_b/fc_b),
        # leaving only write_file(call_a/fc_a) + UNKNOWN. Late cross-call composite receipt
        # call_a|fc_b must STILL be rejected on uncontended lease admission using the raw unpruned batch.
        seed_session(db, "s-mixed-ambig", "cli")
        mixed_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "call_id": "call_a", "response_item_id": "fc_a",
             "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
             "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]}
        seed_messages(db, "s-mixed-ambig", _user("mixed"), mixed_call)
        mixed_hist = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-mixed-ambig", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        assert is_projected_orphan(mixed_hist[-1])
        seed_messages(db, "s-mixed-ambig", {"role": "tool", "tool_call_id": "call_a|fc_b", "content": "ok"})
        adm_mix = _admit(db, "s-mixed-ambig", mixed_hist)
        try:
            assert adm_mix.early_result is None and adm_mix.conversation_history is not None
            assert is_projected_orphan(adm_mix.conversation_history[-1])
        finally:
            if adm_mix.lease is not None:
                adm_mix.lease.release()

        # 5. Fresh store-read projection with two side-effecting calls + one cross-call composite
        # receipt call_a|fc_b must preserve UNKNOWN for BOTH calls.
        seed_session(db, "s-two-write-ambig", "cli")
        two_write_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "call_id": "call_a", "response_item_id": "fc_a",
             "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
             "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
        ]}
        seed_messages(
            db, "s-two-write-ambig",
            _user("two writes"),
            two_write_call,
            {"role": "tool", "tool_call_id": "call_a|fc_b", "content": "ok"},
        )
        repaired_two = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-two-write-ambig", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        projected_ids = {m["tool_call_id"] for m in repaired_two if is_projected_orphan(m)}
        assert projected_ids == {"call_a", "call_b"}

        # 5b. Mixed write+read + ambiguous call_a|fc_b on fresh store read: drop call_a|fc_b as stray,
        # keep UNKNOWN(call_a), prune read_file(call_b), and trailing_tool_run_has_receipt is False.
        from session_rules.recovery import trailing_tool_run_has_receipt
        seed_session(db, "s-mixed-fresh", "cli")
        seed_messages(
            db, "s-mixed-fresh",
            _user("mixed fresh"),
            mixed_call,
            {"role": "tool", "tool_call_id": "call_a|fc_b", "content": "ok"},
        )
        repaired_mix = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-mixed-fresh", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        mix_tools = [m for m in repaired_mix if m.get("role") == "tool"]
        assert len(mix_tools) == 1 and mix_tools[0]["tool_call_id"] == "call_a" and is_projected_orphan(mix_tools[0])
        assert not trailing_tool_run_has_receipt(repaired_mix)

        # 5c. Two writes + ambiguous call_a|fc_b BEFORE both genuine receipts: drop ambiguous, keep both genuine.
        seed_session(db, "s-ambig-before-genuine", "cli")
        seed_messages(
            db, "s-ambig-before-genuine",
            _user("two writes genuine"),
            two_write_call,
            {"role": "tool", "tool_call_id": "call_a|fc_b", "content": "ambiguous"},
            {"role": "tool", "tool_call_id": "call_a", "content": "real-a"},
            {"role": "tool", "tool_call_id": "call_b", "content": "real-b"},
        )
        repaired_gen = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-ambig-before-genuine", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        gen_tools = [m for m in repaired_gen if m.get("role") == "tool"]
        assert [(m["tool_call_id"], m["content"]) for m in gen_tools] == [("call_a", "real-a"), ("call_b", "real-b")]
        assert not any(is_projected_orphan(m) for m in gen_tools)

        # 5d. Split consecutive write assistants on uncontended lease refresh: both receipts, single receipt,
        # and cross-call ambiguous composite across the split span.
        split_a = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "call_id": "call_a", "response_item_id": "fc_a",
             "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
        split_b = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
             "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
        for sid, late_rows, expected_contents in [
            ("s-split-both", [{"role": "tool", "tool_call_id": "call_a", "content": "ok-a"},
                              {"role": "tool", "tool_call_id": "call_b", "content": "ok-b"}],
             [("call_a", "ok-a", False), ("call_b", "ok-b", False)]),
            ("s-split-one", [{"role": "tool", "tool_call_id": "call_b", "content": "ok-b"}],
             [("call_a", None, True), ("call_b", "ok-b", False)]),
            ("s-split-ambig", [{"role": "tool", "tool_call_id": "call_a|fc_b", "content": "ambig"}],
             [("call_a", None, True), ("call_b", None, True)]),
        ]:
            seed_session(db, sid, "cli")
            seed_messages(db, sid, _user("split"), split_a, split_b)
            split_hist = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=True),
                )
            ]
            assert sum(1 for m in split_hist if is_projected_orphan(m)) == 2
            seed_messages(db, sid, *late_rows)
            adm_sp = _admit(db, sid, split_hist)
            try:
                assert adm_sp.early_result is None and adm_sp.conversation_history is not None
                sp_tools = [m for m in adm_sp.conversation_history if m.get("role") == "tool"]
                assert len(sp_tools) == 2
                for msg, (exp_id, exp_content, exp_proj) in zip(sp_tools, expected_contents):
                    assert msg["tool_call_id"] == exp_id
                    assert is_projected_orphan(msg) is exp_proj
                    if exp_content is not None:
                        assert msg["content"] == exp_content
            finally:
                if adm_sp.lease is not None:
                    adm_sp.lease.release()

        # 6. ID-less assistant batch fails closed even if a later round reused the same tool_call_id.
        idless_write = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
        idless_read = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
        stale_idless = [idless_write, {"role": "tool", "tool_call_id": "same", "content": "UNKNOWN", "_projected_orphan": True}]
        reloaded_idless = [
            *stale_idless, _user("read now"), idless_read,
            {"role": "tool", "tool_call_id": "same", "content": "later read"},
        ]
        assert _refresh_resolved_tail_orphans(stale_idless, reloaded_idless) is None
    finally:
        db.close()


def test_retry_read_only_scaffolding_and_ambiguous_or_missing_id_receipts(tmp_path):
    """Retry with prunable read-only scaffolding adopts raw suffix for lease validation (#115325),
    and shared-alias / missing-ID receipts are rejected as strays during store-read repair."""
    import threading
    from types import SimpleNamespace
    from agent.session_persistence import resume_unanswered_history
    from agent.turn_facade_lease import admit_durable_turn_lease
    from persistence.conversation.messages import ConversationRequest
    from session_rules.recovery import is_projected_orphan, trailing_tool_run_has_receipt

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        # 1. Read-only unanswered scaffolding behind DM (including consecutive prior user) is adopted
        # from the raw suffix BEFORE repair so lease UID validation passes (#115325).
        ro_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_ro", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
        for sid, seed_rows, expected_prefix_len in [
            ("s-ro-scaff", [_user("retry ro"), ro_call], 0),
            ("s-ro-scaff-consec", [_user("prior user"), _user("retry ro"), ro_call], 1),
        ]:
            seed_session(db, sid, "api_server")
            seed_messages(db, sid, *seed_rows)
            ro_hist = [m.as_openai_message() for m in db.messages.read_conversation(sid)]
            lock = threading.Lock()
            ro_agent = SimpleNamespace(
                session_id=sid, persistence=db, _session_db=object(), _persist_disabled=False,
                _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
                _pending_cli_user_message=None, _session_db_persisted_count=0,
                _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
            )
            resume_unanswered_history(ro_hist, "retry ro", ro_agent)
            assert ro_agent._adopted_turn is not None and len(ro_hist) == expected_prefix_len
            adm_ro = admit_durable_turn_lease(
                ro_agent, session_id=sid, relay_turn_id="t-ro",
                task_context={"platform": "api_server", "session_id": sid},
                conversation_history=ro_hist,
            )
            try:
                assert adm_ro.early_result is None
                assert adm_ro.conversation_history is not None
                assert len(adm_ro.conversation_history) == expected_prefix_len
            finally:
                if adm_ro.lease is not None:
                    adm_ro.lease.release()

        # 2. Shared secondary alias (read_file(call_a, fc_b) + write_file(call_b, fc_b) + tool(fc_b)):
        # drop ambiguous tool(fc_b), project UNKNOWN(call_b), prune read_file(call_a), non-receipt tail.
        seed_session(db, "s-shared-alias", "cli")
        shared_alias_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "call_id": "call_a", "response_item_id": "fc_b",
             "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
             "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
        ]}
        seed_messages(
            db, "s-shared-alias", _user("shared alias"), shared_alias_call,
            {"role": "tool", "tool_call_id": "fc_b", "content": "ambiguous"},
        )
        repaired_sa = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-shared-alias", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        sa_tools = [m for m in repaired_sa if m.get("role") == "tool"]
        assert len(sa_tools) == 1 and sa_tools[0]["tool_call_id"] == "call_b" and is_projected_orphan(sa_tools[0])
        assert not trailing_tool_run_has_receipt(repaired_sa)

        # 3. Missing-ID tool row is retired as stray during repair rather than counting as a receipt.
        mixed_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "call_id": "call_a", "response_item_id": "fc_a",
             "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
             "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ]}
        seed_session(db, "s-missing-id-tool", "cli")
        seed_messages(
            db, "s-missing-id-tool", _user("missing id"), mixed_call,
            {"role": "tool", "content": "orphan no id"},
        )
        repaired_mid = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-missing-id-tool", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        mid_tools = [m for m in repaired_mid if m.get("role") == "tool"]
        assert len(mid_tools) == 1 and mid_tools[0]["tool_call_id"] == "call_a" and is_projected_orphan(mid_tools[0])
        assert not trailing_tool_run_has_receipt(repaired_mid)

        # 4. Mixed read_file(a) + write_file(b) batch: late receipt for pruned read_file(a) alone
        # AND both late receipts arriving before uncontended lease admission must reconcile identically
        # to a fresh store read (restoring the pruned read-only call and its receipt).
        rw_call = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_r", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            {"id": "call_w", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
        ]}
        for sid, late_rows, expected_shape in [
            ("s-rw-read-only", [{"role": "tool", "tool_call_id": "call_r", "content": "read-ok"}],
             [("call_r", False), ("call_w", True)]),
            ("s-rw-both", [{"role": "tool", "tool_call_id": "call_r", "content": "read-ok"},
                           {"role": "tool", "tool_call_id": "call_w", "content": "write-ok"}],
             [("call_r", False), ("call_w", False)]),
        ]:
            seed_session(db, sid, "cli")
            seed_messages(db, sid, _user("read and write"), rw_call)
            rw_hist = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=True),
                )
            ]
            assert [(m["tool_call_id"], is_projected_orphan(m)) for m in rw_hist if m.get("role") == "tool"] == [("call_w", True)]
            seed_messages(db, sid, *late_rows)
            lock = threading.Lock()
            rw_agent = SimpleNamespace(
                session_id=sid, persistence=db, _session_db=object(), _persist_disabled=False,
                _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
                _pending_cli_user_message=None, _session_db_persisted_count=0,
                _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
            )
            adm_rw = admit_durable_turn_lease(
                rw_agent, session_id=sid, relay_turn_id="t-rw",
                task_context={"platform": "cli", "session_id": sid}, conversation_history=rw_hist,
            )
            try:
                assert adm_rw.early_result is None and adm_rw.conversation_history is not None
                admitted_tools = [
                    (m["tool_call_id"], is_projected_orphan(m))
                    for m in adm_rw.conversation_history if m.get("role") == "tool"
                ]
                assert admitted_tools == expected_shape
                assert trailing_tool_run_has_receipt(adm_rw.conversation_history)
            finally:
                if adm_rw.lease is not None:
                    adm_rw.lease.release()
    finally:
        db.close()


def test_lease_tail_refresh_compaction_coverage_and_codex_boundary(tmp_path):
    """Uncontended lease tail refresh must preserve exact compaction row coverage for
    superseded provisional predecessors, leading stray rows, and subsequently pruned
    read-only assistants (in both include_row_ids modes) without crossing Codex boundaries."""
    import threading
    from types import SimpleNamespace
    from agent.compaction.conversation_compression_archive import held_archive_coverage
    from agent.turn_facade_lease import admit_durable_turn_lease
    from persistence.conversation.messages import ConversationRequest
    from session_rules.recovery import is_projected_orphan

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        # 1. Superseded provisional predecessor (verification_required / verify_hook_continue),
        # tested with BOTH include_row_ids=True and include_row_ids=False on the initial caller read:
        # uncontended lease refresh must preserve exact compaction row coverage (including the draft).
        for idx, (reason, with_row_ids) in enumerate((
            ("verification_required", True),
            ("verify_hook_continue", True),
            ("verification_required", False),
            ("verify_hook_continue", False),
        )):
            sid = f"s-prov-cov-{idx}"
            seed_session(db, sid, "cli")
            prov_draft = {"role": "assistant", "content": "draft", "finish_reason": reason}
            surv_write = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_w", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
            seed_messages(db, sid, _user("run it"), prov_draft, surv_write)
            prov_hist = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=with_row_ids),
                )
            ]
            assert is_projected_orphan(prov_hist[-1])
            seed_messages(db, sid, {"role": "tool", "tool_call_id": "call_w", "content": "saved"})
            fresh_prov = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=True),
                )
            ]
            lock = threading.Lock()
            prov_agent = SimpleNamespace(
                session_id=sid, persistence=db, _session_db=object(), _persist_disabled=False,
                _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
                _pending_cli_user_message=None, _session_db_persisted_count=0,
                _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
            )
            adm_prov = admit_durable_turn_lease(
                prov_agent, session_id=sid, relay_turn_id=f"t-prov-{idx}",
                task_context={"platform": "cli", "session_id": sid}, conversation_history=prov_hist,
            )
            try:
                assert adm_prov.early_result is None and adm_prov.conversation_history is not None
                assert not is_projected_orphan(adm_prov.conversation_history[-1])
                assert adm_prov.conversation_history[-1]["content"] == "saved"
                adm_cov, _ = held_archive_coverage(adm_prov.conversation_history)
                fresh_cov, _ = held_archive_coverage(fresh_prov)
                if with_row_ids:
                    assert adm_cov == fresh_cov
                else:
                    # User row (fresh_cov[0]) was loaded without _row_id; draft + write + receipt must all be covered.
                    assert set(fresh_cov[1:]).issubset(set(adm_cov))
            finally:
                if adm_prov.lease is not None:
                    adm_prov.lease.release()

        # 6. Codex interim write_file after a provisional draft must NOT duplicate the draft on refresh.
        seed_session(db, "s-codex-after-prov", "cli")
        ord_asst = {"role": "assistant", "content": "working"}
        prov_draft = {"role": "assistant", "content": "draft", "finish_reason": "verification_required"}
        codex_write = {
            "role": "assistant", "content": "",
            "codex_reasoning_items": [{"id": "rs_1", "type": "reasoning", "encrypted_content": "x"}],
            "tool_calls": [{"id": "call_cw", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}],
        }
        seed_messages(db, "s-codex-after-prov", _user("go"), ord_asst, prov_draft, codex_write)
        cx_hist = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-codex-after-prov", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        seed_messages(db, "s-codex-after-prov", {"role": "tool", "tool_call_id": "call_cw", "content": "saved"})
        fresh_cx = [
            m.as_openai_message()
            for m in db.messages.read_conversation(
                "s-codex-after-prov", ConversationRequest(repair_alternation=True, include_row_ids=True),
            )
        ]
        lock = threading.Lock()
        cx_agent = SimpleNamespace(
            session_id="s-codex-after-prov", persistence=db, _session_db=object(), _persist_disabled=False,
            _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
            _pending_cli_user_message=None, _session_db_persisted_count=0,
            _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
        )
        adm_cx = admit_durable_turn_lease(
            cx_agent, session_id="s-codex-after-prov", relay_turn_id="t-cx",
            task_context={"platform": "cli", "session_id": "s-codex-after-prov"}, conversation_history=cx_hist,
        )
        try:
            assert adm_cx.early_result is None and adm_cx.conversation_history is not None
            assert [(m["role"], m.get("content")) for m in adm_cx.conversation_history] == [
                (m["role"], m.get("content")) for m in fresh_cx
            ]
            assert held_archive_coverage(adm_cx.conversation_history) == held_archive_coverage(fresh_cx)
        finally:
            if adm_cx.lease is not None:
                adm_cx.lease.release()

        # 7. Leading dropped stray tool row absorbed onto the first assistant must survive tail refresh
        # for BOTH include_row_ids=True and include_row_ids=False caller histories.
        for idx, with_row_ids in enumerate((True, False)):
            sid = f"s-leading-stray-{idx}"
            seed_session(db, sid, "cli")
            stray_first = {"role": "tool", "tool_call_id": "stray_0", "content": "orphan"}
            write_after_stray = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_ls", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
            seed_messages(db, sid, stray_first, write_after_stray)
            ls_hist = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=with_row_ids),
                )
            ]
            seed_messages(db, sid, {"role": "tool", "tool_call_id": "call_ls", "content": "saved"})
            fresh_ls = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=True),
                )
            ]
            lock = threading.Lock()
            ls_agent = SimpleNamespace(
                session_id=sid, persistence=db, _session_db=object(), _persist_disabled=False,
                _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
                _pending_cli_user_message=None, _session_db_persisted_count=0,
                _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
            )
            adm_ls = admit_durable_turn_lease(
                ls_agent, session_id=sid, relay_turn_id=f"t-ls-{idx}",
                task_context={"platform": "cli", "session_id": sid}, conversation_history=ls_hist,
            )
            try:
                assert adm_ls.early_result is None and adm_ls.conversation_history is not None
                assert held_archive_coverage(adm_ls.conversation_history) == held_archive_coverage(fresh_ls)
            finally:
                if adm_ls.lease is not None:
                    adm_ls.lease.release()

        # 8. Subsequently pruned read-only assistant retired onto the last genuine receipt must
        # retain its compaction coverage on uncontended lease admission (both include_row_ids modes).
        for idx, with_row_ids in enumerate((True, False)):
            sid = f"s-trailing-pruned-{idx}"
            seed_session(db, sid, "cli")
            rw_pair = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                {"id": "call_b", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            ]}
            pruned_ro = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_c", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
            seed_messages(
                db, sid, _user("go"), rw_pair,
                {"role": "tool", "tool_call_id": "call_a", "content": "ok-a"},
                pruned_ro,
            )
            tp_hist = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=with_row_ids),
                )
            ]
            before_cov = held_archive_coverage(tp_hist)
            lock = threading.Lock()
            tp_agent = SimpleNamespace(
                session_id=sid, persistence=db, _session_db=object(), _persist_disabled=False,
                _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
                _pending_cli_user_message=None, _session_db_persisted_count=0,
                _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
            )
            adm_tp = admit_durable_turn_lease(
                tp_agent, session_id=sid, relay_turn_id=f"t-tp-{idx}",
                task_context={"platform": "cli", "session_id": sid}, conversation_history=tp_hist,
            )
            try:
                assert adm_tp.early_result is None and adm_tp.conversation_history is not None
                assert held_archive_coverage(adm_tp.conversation_history) == before_cov
            finally:
                if adm_tp.lease is not None:
                    adm_tp.lease.release()

        # 9. Folded assistant occurrences reusing the same provider ID (llama.cpp constant IDs)
        # with distinct durable occurrence UIDs: a receipt for occ2 (read_file) must NEVER erase
        # the UNKNOWN warning for occ1 (write_file), on both fresh store read and lease refresh.
        from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS
        for idx, with_row_ids in enumerate((True, False)):
            sid = f"s-folded-reused-id-{idx}"
            seed_session(db, sid, "cli")
            from persistence.conversation.messages import NewMessage
            occ1, occ2 = "1" * 32, "2" * 32
            write_occ1 = {
                "role": "assistant", "content": "",
                TOOL_CALL_UIDS: {"same": occ1},
                "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}],
            }
            read_occ2 = {
                "role": "assistant", "content": "",
                TOOL_CALL_UIDS: {"same": occ2},
                "tool_calls": [{"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            }
            db.messages.append_batch(sid, [NewMessage.from_live(_user("two calls")), NewMessage.from_live(write_occ1)])
            caller_hist = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=with_row_ids),
                )
            ]
            assert is_projected_orphan(caller_hist[-1])
            db.messages.append_batch(
                sid,
                [NewMessage.from_live(read_occ2),
                 NewMessage.from_live({"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: occ2, "content": "read data"})],
            )
            fresh_folded = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    sid, ConversationRequest(repair_alternation=True, include_row_ids=with_row_ids),
                )
            ]
            fresh_tools = [(m.get(TOOL_CALL_UID), is_projected_orphan(m), m.get("content"))
                           for m in fresh_folded if m.get("role") == "tool"]
            assert len(fresh_tools) == 2
            assert fresh_tools[0][1] is True and fresh_tools[0][0] != fresh_tools[1][0]
            assert fresh_tools[1][1] is False and fresh_tools[1][2] == "read data"
            lock = threading.Lock()
            f_agent = SimpleNamespace(
                session_id=sid, persistence=db, _session_db=object(), _persist_disabled=False,
                _active_turn_lease=None, _session_db_created=True, _adopted_turn=None,
                _pending_cli_user_message=None, _session_db_persisted_count=0,
                _interrupt_requested=False, _liveness_activity_lock=lambda: lock,
            )
            adm_f = admit_durable_turn_lease(
                f_agent, session_id=sid, relay_turn_id=f"t-fold-{idx}",
                task_context={"platform": "cli", "session_id": sid}, conversation_history=caller_hist,
            )
            try:
                assert adm_f.early_result is None and adm_f.conversation_history is not None
                adm_tools = [(m.get(TOOL_CALL_UID), is_projected_orphan(m), m.get("content"))
                             for m in adm_f.conversation_history if m.get("role") == "tool"]
                assert adm_tools == fresh_tools
            finally:
                if adm_f.lease is not None:
                    adm_f.lease.release()
    finally:
        db.close()
