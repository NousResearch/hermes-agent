"""Regression tests for reciprocal, overlapping, and reverse-completion tool-call alias ownership."""

from __future__ import annotations

from tests.agent.test_replay_occurrence_uids import _dummy_agent


def test_reciprocal_composite_and_split_alias_ownership(tmp_path):
    """Verify R44 P2-1: reciprocal composite (a|b vs b|a) and split (id=a,resp=b vs id=b,resp=a) aliases
    preserve exact ordered durable UID ownership [A, B] and wire outputs across all 3 transports."""
    import json
    import sqlite3
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from persistence.conversation.messages import ConversationRequest, NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    dummy_agent = _dummy_agent()
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        for style in ("composite", "split"):
            tcs = (
                [
                    {"id": "a|b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
                    {"id": "b|a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
                ]
                if style == "composite"
                else [
                    {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
                    {"id": "b", "response_item_id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
                ]
            )
            for strip_uid in (False, True):
                sid = f"s-r44-{style}-{int(strip_uid)}"
                seed_session(db, sid, "cli")
                rows = [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": tcs},
                    {"role": "tool", "tool_call_id": "a|b", "tool_name": "write_file", "content": "saved A"},
                    {"role": "tool", "tool_call_id": "b|a", "tool_name": "write_file", "content": "saved B"},
                ]
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in rows])
                with sqlite3.connect(tmp_path / "state.db") as conn:
                    asst_uids = json.loads(conn.execute(
                        "SELECT tool_call_uids FROM messages WHERE session_id = ? AND role = 'assistant'", (sid,),
                    ).fetchone()[0])
                    tool_uids = [r[0] for r in conn.execute(
                        "SELECT tool_call_uid FROM messages WHERE session_id = ? AND role = 'tool' ORDER BY id ASC", (sid,),
                    ).fetchall()]
                    assert tool_uids == [asst_uids["a"], asst_uids["b"]]
                    if strip_uid:
                        conn.execute("UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool'", (sid,))
                loaded = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
                loaded.append({"role": "user", "content": "next"})
                built, _ = build_api_messages(
                    dummy_agent, loaded, ext_prefetch_cache={}, plugin_user_context="",
                    active_system_prompt="sys", current_turn_user_idx=len(loaded) - 1,
                )
                san = sanitize_api_messages(built)
                for prov in ("openai", "mistral"):
                    w = ChatCompletionsTransport().convert_messages(san, provider=prov)
                    assert [m["content"] for m in w if m["role"] == "tool"] == ["saved A", "saved B"]
                resp = _chat_messages_to_responses_input(san)
                assert [it["output"] for it in resp if it.get("type") == "function_call_output"] == ["saved A", "saved B"]
    finally:
        db.close()


def test_uidless_reciprocal_split_and_reverse_completion_order(tmp_path):
    """Verify R45 P2-1 (fully UID-less reciprocal split calls) and R45 P2-2 (reverse-completion ordering)."""
    from persistence.conversation.messages import ConversationRequest, NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from session_rules.turns import _DB_PERSISTED_MARKER, repair_message_sequence
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        for style in ("composite", "split"):
            tcs = (
                [
                    {"id": "a|b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
                    {"id": "b|a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
                ]
                if style == "composite"
                else [
                    {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
                    {"id": "b", "response_item_id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
                ]
            )
            sid = f"s-r45-rev-{style}"
            seed_session(db, sid, "cli")
            rows = [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": tcs},
                {"role": "tool", "tool_call_id": "b|a", "tool_name": "write_file", "content": "saved B"},
                {"role": "tool", "tool_call_id": "a|b", "tool_name": "write_file", "content": "saved A"},
            ]
            db.messages.append_batch(sid, [NewMessage.from_live(r) for r in rows])
            loaded_r = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
            assert [m["content"] for m in loaded_r if m["role"] == "tool"] == ["saved A", "saved B"]

        asst_uidless = {
            "role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
            "tool_calls": [
                {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
                {"id": "b", "response_item_id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
            ],
        }
        ra = {"role": "tool", "tool_call_id": "a|b", "tool_name": "write_file", "content": "saved A", _DB_PERSISTED_MARKER: True}
        rb = {"role": "tool", "tool_call_id": "b|a", "tool_name": "write_file", "content": "saved B", _DB_PERSISTED_MARKER: True}
        for rcpts, expect in (
            ([ra, rb], ("saved A", "saved B")),
            ([rb, ra], ("saved A", "saved B")),
            ([ra], ("saved A", "UNKNOWN")),
            ([], ("UNKNOWN", "UNKNOWN")),
        ):
            m_u = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, dict(asst_uidless),
                   *(dict(r) for r in rcpts), {"role": "user", "content": "next"}]
            repair_message_sequence(None, m_u, store_read=True)
            t_u = [str(m.get("content", "")) for m in m_u if m["role"] == "tool"]
            assert len(t_u) == 2
            assert all(exp in got for exp, got in zip(expect, t_u))
    finally:
        db.close()


def test_overlapping_pair_lattice_zero_receipt_and_reverse_wire_pairing():
    """Verify R46 P2-1/P2-2 and R47 P2-1/P2-2 across overlapping (primary, secondary) lattices."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from session_rules.turns import _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()
    lattice = [
        {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
        {"id": "a", "response_item_id": "c", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
        {"id": "d", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"C"}'}},
        {"id": "d", "response_item_id": "c", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"D"}'}},
    ]
    asst = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": lattice}
    zero = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, dict(asst), {"role": "user", "content": "next"}]
    repair_message_sequence(None, zero, store_read=True)
    zt = [str(m.get("content", "")) for m in zero if m["role"] == "tool"]
    assert len(zt) == 4 and all("UNKNOWN" in c for c in zt)

    rcpts = [
        {"role": "tool", "tool_call_id": cid, "tool_name": "write_file", "content": label, _DB_PERSISTED_MARKER: True}
        for cid, label in (("d|c", "dc"), ("d|b", "db"), ("a|c", "ac"), ("a|b", "ab"))
    ]
    full = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, dict(asst), *rcpts, {"role": "user", "content": "next"}]
    repair_message_sequence(None, full, store_read=True)
    assert [m["content"] for m in full if m["role"] == "tool"] == ["ab", "ac", "db", "dc"]
    built, _ = build_api_messages(
        dummy_agent, full, ext_prefetch_cache={}, plugin_user_context="",
        active_system_prompt="sys", current_turn_user_idx=len(full) - 1,
    )
    san = sanitize_api_messages(built)
    assert [m["content"] for m in san if m["role"] == "tool"] == ["ab", "ac", "db", "dc"]
    for prov in ("openai", "mistral"):
        w = ChatCompletionsTransport().convert_messages(san, provider=prov)
        assert [m["content"] for m in w if m["role"] == "tool"] == ["ab", "ac", "db", "dc"]
    resp = _chat_messages_to_responses_input(san)
    assert [it["output"] for it in resp if it.get("type") == "function_call_output"] == ["ab", "ac", "db", "dc"]

    # R47 P2-1: bare call A(a, -) alongside B(a, b) and D(d, b) preserves all 3 UNKNOWNs.
    t3 = [
        {"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
        {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
        {"id": "d", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"D"}'}},
    ]
    z3 = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
          {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": t3},
          {"role": "user", "content": "next"}]
    repair_message_sequence(None, z3, store_read=True)
    assert [m["tool_call_id"] for m in z3 if m["role"] == "tool"] == ["a", "a|b", "d"]

    # R47 P2-2: reciprocal keepers A(a,b), B(a,c), C(b,a), D(b,c) keep 1:1 wire ID correspondence.
    rk = [
        {"id": p, "response_item_id": s, "type": "function", "function": {"name": "write_file", "arguments": f'{{"path":"{p}{s}"}}'}}
        for p, s in (("a", "b"), ("a", "c"), ("b", "a"), ("b", "c"))
    ]
    zr = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
          {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": rk},
          {"role": "user", "content": "next"}]
    repair_message_sequence(None, zr, store_read=True)
    br, _ = build_api_messages(dummy_agent, zr, ext_prefetch_cache={}, plugin_user_context="",
                               active_system_prompt="sys", current_turn_user_idx=len(zr) - 1)
    sr = sanitize_api_messages(br)
    for prov in ("openai", "mistral"):
        wr = ChatCompletionsTransport().convert_messages(sr, provider=prov)
        a_ids = [tc["id"] for m in wr if m["role"] == "assistant" for tc in (m.get("tool_calls") or ())]
        assert a_ids == [m["tool_call_id"] for m in wr if m["role"] == "tool"] and len(set(a_ids)) == 4
    rr = _chat_messages_to_responses_input(sr)
    assert [it["call_id"] for it in rr if it.get("type") == "function_call"] == [
        it["call_id"] for it in rr if it.get("type") == "function_call_output"
    ]


def test_mixed_name_overlapping_alias_lattice_and_shared_uid():
    """Verify R48 P2-1: mixed-name overlapping lattice A(write_file, a, -), B(write_file, a, b),
    C(read_file|patch, a, b) across zero receipts, genuine C receipt, UID-less & shared-UID,
    reversed call order, and exact 1:1 wire correspondence across all 3 transports."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()
    shared = "1" * 32
    for third_tool in ("read_file", "patch"):
        for has_c_receipt in (False, True):
            for shared_uid in (False, True):
                for reverse_calls in (False, True):
                    calls = [
                        {"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
                        {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
                        {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": third_tool, "arguments": '{"path":"C"}'}},
                    ]
                    if reverse_calls:
                        calls = list(reversed(calls))
                    asst = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": calls}
                    if shared_uid:
                        asst[TOOL_CALL_UIDS] = {"a": [shared, shared, shared]}
                    msgs = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, asst]
                    if has_c_receipt:
                        c_row = {
                            "role": "tool", "tool_call_id": "a|b", "tool_name": third_tool,
                            "content": "c-ok", _DB_PERSISTED_MARKER: True,
                        }
                        if shared_uid:
                            c_row[TOOL_CALL_UID] = shared
                        msgs.append(c_row)
                    msgs.append({"role": "user", "content": "next"})
                    repair_message_sequence(None, msgs, store_read=True)
                    t_rows = [str(m.get("content", "")) for m in msgs if m["role"] == "tool"]
                    exp_unknowns = 3 if (third_tool == "patch" and not has_c_receipt) else 2
                    exp_total = exp_unknowns + (1 if has_c_receipt else 0)
                    assert len(t_rows) == exp_total
                    assert sum("UNKNOWN" in c for c in t_rows) == exp_unknowns
                    if has_c_receipt:
                        assert "c-ok" in t_rows
                    built, _ = build_api_messages(
                        dummy_agent, msgs, ext_prefetch_cache={}, plugin_user_context="",
                        active_system_prompt="sys", current_turn_user_idx=len(msgs) - 1,
                    )
                    san = sanitize_api_messages(built)
                    for prov in ("openai", "mistral"):
                        w = ChatCompletionsTransport().convert_messages(san, provider=prov)
                        a_ids = [tc["id"] for m in w if m["role"] == "assistant" for tc in (m.get("tool_calls") or ())]
                        r_ids = [m["tool_call_id"] for m in w if m["role"] == "tool"]
                        assert a_ids == r_ids and len(set(a_ids)) == exp_total
                    resp = _chat_messages_to_responses_input(san)
                    fc_ids = [it["call_id"] for it in resp if it.get("type") == "function_call"]
                    fo_ids = [it["call_id"] for it in resp if it.get("type") == "function_call_output"]
                    assert fc_ids == fo_ids and len(set(fc_ids)) == exp_total


def test_mixed_bare_owner_lattice_all_permutations():
    """Verify R49 P2-1: A(write_file, a, -), B(write_file, a, b), C(patch, a, -) preserves all 3
    distinguishable calls across all 6 call orderings, zero & genuine C receipts, UID-less & shared-UID,
    and exact 1:1 wire correspondence across OpenAI Chat, Mistral Chat, and Codex Responses."""
    import itertools
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()
    shared = "2" * 32
    base_calls = (
        {"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
        {"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
        {"id": "a", "type": "function", "function": {"name": "patch", "arguments": '{"path":"C"}'}},
    )
    for perm in itertools.permutations(base_calls):
        for has_c_receipt in (False, True):
            for shared_uid in (False, True):
                asst = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": [dict(c) for c in perm]}
                if shared_uid:
                    asst[TOOL_CALL_UIDS] = {"a": [shared, shared, shared]}
                msgs = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, asst]
                if has_c_receipt:
                    c_row = {
                        "role": "tool", "tool_call_id": "a", "tool_name": "patch",
                        "content": "c-ok", _DB_PERSISTED_MARKER: True,
                    }
                    if shared_uid:
                        c_row[TOOL_CALL_UID] = shared
                    msgs.append(c_row)
                msgs.append({"role": "user", "content": "next"})
                repair_message_sequence(None, msgs, store_read=True)
                t_rows = [str(m.get("content", "")) for m in msgs if m["role"] == "tool"]
                assert len(t_rows) == 3
                assert sum("UNKNOWN" in c for c in t_rows) == (2 if has_c_receipt else 3)
                if has_c_receipt:
                    assert "c-ok" in t_rows
                built, _ = build_api_messages(
                    dummy_agent, msgs, ext_prefetch_cache={}, plugin_user_context="",
                    active_system_prompt="sys", current_turn_user_idx=len(msgs) - 1,
                )
                san = sanitize_api_messages(built)
                for prov in ("openai", "mistral"):
                    w = ChatCompletionsTransport().convert_messages(san, provider=prov)
                    a_ids = [tc["id"] for m in w if m["role"] == "assistant" for tc in (m.get("tool_calls") or ())]
                    r_ids = [m["tool_call_id"] for m in w if m["role"] == "tool"]
                    assert a_ids == r_ids and len(set(a_ids)) == 3
                resp = _chat_messages_to_responses_input(san)
                fc_ids = [it["call_id"] for it in resp if it.get("type") == "function_call"]
                fo_ids = [it["call_id"] for it in resp if it.get("type") == "function_call_output"]
                assert fc_ids == fo_ids and len(set(fc_ids)) == 3


def test_residual_bare_uid_wire_disambiguation_all_permutations():
    """Verify R50 P2-1: two-stage residual wire-ID allocation preserves all calls, exact path arguments,
    UNKNOWN warnings, and 1:1 wire correspondence across all permutations and all 3 transports for:
      1. Mixed UID/UID-less: A(a, -, U1), B(a, b, U1), C(a, -, None) (6 permutations)
      2. Exclusively UID-bearing: A(a, -, U1), B(a, b, U1), C(a, -, U2), D(a, c, U2) (24 permutations)"""
    import itertools
    import json
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from session_rules.turns import TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()
    u1, u2 = "1" * 32, "2" * 32
    cases = (
        (
            ({"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}}, u1, "A"),
            ({"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}}, u1, "B"),
            ({"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"C"}'}}, None, "C"),
        ),
        (
            ({"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}}, u1, "A"),
            ({"id": "a", "response_item_id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}}, u1, "B"),
            ({"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"C"}'}}, u2, "C"),
            ({"id": "a", "response_item_id": "c", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"D"}'}}, u2, "D"),
        ),
    )
    for specs in cases:
        n = len(specs)
        for perm in itertools.permutations(specs):
            tcs = [dict(c) for c, _, _ in perm]
            uids = [u for _, u, _ in perm]
            expected_paths = [p for _, _, p in perm]
            asst = {
                "role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                "tool_calls": tcs, TOOL_CALL_UIDS: {"a": uids},
            }
            msgs = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, asst, {"role": "user", "content": "next"}]
            repair_message_sequence(None, msgs, store_read=True)
            built, _ = build_api_messages(
                dummy_agent, msgs, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs) - 1,
            )
            san = sanitize_api_messages(built)
            for prov in ("openai", "mistral"):
                w = ChatCompletionsTransport().convert_messages(san, provider=prov)
                a_tcs = [tc for m in w if m["role"] == "assistant" for tc in (m.get("tool_calls") or ())]
                t_rows = [m for m in w if m["role"] == "tool"]
                assert [json.loads(tc["function"]["arguments"])["path"] for tc in a_tcs] == expected_paths
                a_ids = [tc["id"] for tc in a_tcs]
                assert a_ids == [m["tool_call_id"] for m in t_rows] and len(set(a_ids)) == n
                assert all("UNKNOWN" in str(m.get("content", "")) for m in t_rows)
            resp = _chat_messages_to_responses_input(san)
            fcs = [it for it in resp if it.get("type") == "function_call"]
            fos = [it for it in resp if it.get("type") == "function_call_output"]
            assert [json.loads(it["arguments"])["path"] for it in fcs] == expected_paths
            fc_ids = [it["call_id"] for it in fcs]
            assert fc_ids == [it["call_id"] for it in fos] and len(set(fc_ids)) == n
            assert all("UNKNOWN" in str(it.get("output", "")) for it in fos)
