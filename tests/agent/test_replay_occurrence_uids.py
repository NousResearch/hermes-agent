"""Regression tests for durable occurrence-UID replay pairing, pruning, and wire aliasing."""

from types import SimpleNamespace


def _dummy_agent() -> SimpleNamespace:
    return SimpleNamespace(
        _current_turn_timestamp=None,
        _memory_manager=None,
        _prefetched_memory_context=None,
        _prefetched_context_engine_context=None,
        _context_engine=None,
        ephemeral_system_prompt=None,
        _cached_system_prompt="sys",
        _memory_prompt_block=None,
        _hook_registry=None,
        session_id="s-build",
        platform="cli",
        model="gpt-5",
        provider="openai",
        api_mode="chat_completions",
        _copy_reasoning_content_for_api=lambda *_: None,
        _should_sanitize_tool_calls=lambda: False,
    )


def test_occurrence_uid_sanitization_pruning_shared_uid_and_distinct_aliases():
    """Verify occurrence-UID invariants across sanitize_api_messages, build_api_messages,
    pruning UID rebuild, shared-UID single responses, and distinct secondary item aliases."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.message_metadata import PERSISTENCE_ONLY_MESSAGE_FIELDS
    from agent.turn_context import build_api_messages
    from session_rules.recovery import is_projected_orphan
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()

    # 1. Direct sanitize_api_messages preserves BOTH folded occurrences in BOTH orderings with unique wire IDs.
    for order in ("write-first", "read-first"):
        if order == "write-first":
            calls = [
                {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
                {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ]
            uids = {"same": ["occ1", "occ2"]}
            results = [
                {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ1",
                 "content": "UNKNOWN", "_projected_orphan": True},
                {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ2", "content": "read data"},
            ]
        else:
            calls = [
                {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
            ]
            uids = {"same": ["occ2", "occ1"]}
            results = [
                {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ2", "content": "read data"},
                {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ1",
                 "content": "UNKNOWN", "_projected_orphan": True},
            ]
        msgs = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": calls, TOOL_CALL_UIDS: uids},
            *results,
        ]
        san = sanitize_api_messages(msgs)
        asst = next(m for m in san if m["role"] == "assistant")
        tools = [m for m in san if m["role"] == "tool"]
        assert len(asst["tool_calls"]) == 2 and len(tools) == 2
        call_ids = [tc["id"] for tc in asst["tool_calls"]]
        assert len(set(call_ids)) == 2
        assert [t["tool_call_id"] for t in tools] == call_ids
        assert any("UNKNOWN" in t["content"] for t in tools)
        assert any(t["content"] == "read data" for t in tools)

    # 2. Pruning unanswered read_file(same, occ2) before write_file(same, occ1) rebuilds TOOL_CALL_UIDS -> occ1.
    prune_msgs = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "occ2"},
         "tool_calls": [{"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "occ1"},
         "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]},
    ]
    repair_message_sequence(None, prune_msgs, store_read=True)
    asst_p = next(m for m in prune_msgs if m["role"] == "assistant")
    tool_p = next(m for m in prune_msgs if m["role"] == "tool")
    assert len(asst_p["tool_calls"]) == 1
    assert asst_p[TOOL_CALL_UIDS] == {"same": "occ1"}
    assert tool_p.get(TOOL_CALL_UID) == "occ1" and is_projected_orphan(tool_p)

    # 3. Single response repeating a same-name ID under ONE shared UID does not produce an orphan receipt.
    shared_msgs = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "occ1"},
         "tool_calls": [
             {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
             {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
         ]},
        {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ1", "content": "ok", _DB_PERSISTED_MARKER: True},
    ]
    repair_message_sequence(None, shared_msgs, store_read=True)
    assert [m["role"] for m in shared_msgs] == ["user", "assistant", "tool"]

    # 4. Reused primary ID with distinct secondary item aliases (fc_a vs fc_b) preserves zero-receipt write.
    alias_msgs = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "occ1"},
         "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_a",
                         "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "occ2"},
         "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_b",
                         "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
    ]
    repair_message_sequence(None, alias_msgs, store_read=True)
    assert [m["role"] for m in alias_msgs] == ["user", "assistant", "tool"]
    assert len(alias_msgs[1]["tool_calls"]) == 1 and alias_msgs[1][TOOL_CALL_UIDS] == {"same": "occ1"}
    assert is_projected_orphan(alias_msgs[2]) and alias_msgs[2].get(TOOL_CALL_UID) == "occ1"

    # 5. FULL production send path (repair -> build_api_messages -> sanitize_api_messages)
    # preserves BOTH folded occurrences in BOTH orderings and strips all internal metadata.
    for order in ("write-first", "read-first"):
        w_asst = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                  TOOL_CALL_UIDS: {"same": "occ1"},
                  "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
        r_asst = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                  TOOL_CALL_UIDS: {"same": "occ2"},
                  "tool_calls": [{"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
        r_res = {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ2",
                 "content": "read data", _DB_PERSISTED_MARKER: True}
        raw = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            *([w_asst, r_asst] if order == "write-first" else [r_asst, w_asst]),
            r_res,
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, raw, store_read=True)
        built, _ = build_api_messages(
            dummy_agent, raw, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(raw) - 1,
        )
        san = sanitize_api_messages(built)
        asst = next(m for m in san if m["role"] == "assistant")
        tools = [m for m in san if m["role"] == "tool"]
        assert len(asst["tool_calls"]) == 2 and len(tools) == 2
        assert len({tc["id"] for tc in asst["tool_calls"]}) == 2
        assert any("UNKNOWN" in t["content"] for t in tools)
        assert any(t["content"] == "read data" for t in tools)
        for m in san:
            assert not (PERSISTENCE_ONLY_MESSAGE_FIELDS & m.keys())

    # 6. Zero-receipt shared-UID batch preserves side-effecting call on the FULL wire send path
    # in ALL 4 orderings (with and without secondary item aliases).
    for calls_pair in (
        [{"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
         {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}],
        [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
         {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        [{"id": "same", "call_id": "same", "response_item_id": "fc_a",
          "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
         {"id": "same", "call_id": "same", "response_item_id": "fc_b",
          "type": "function", "function": {"name": "write_file", "arguments": "{}"}}],
        [{"id": "same", "call_id": "same", "response_item_id": "fc_a",
          "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
         {"id": "same", "call_id": "same", "response_item_id": "fc_b",
          "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
    ):
        sh_msgs = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
             TOOL_CALL_UIDS: {"same": "u1"}, "tool_calls": calls_pair},
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, sh_msgs, store_read=True)
        assert [m["role"] for m in sh_msgs] == ["user", "assistant", "tool", "user"]
        assert is_projected_orphan(sh_msgs[2]) and sh_msgs[2].get(TOOL_CALL_UID) == "u1"
        built_sh, _ = build_api_messages(
            dummy_agent, sh_msgs, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(sh_msgs) - 1,
        )
        san_sh = sanitize_api_messages(built_sh)
        asst_sh = next(m for m in san_sh if m["role"] == "assistant")
        tools_sh = [m for m in san_sh if m["role"] == "tool"]
        assert len(asst_sh["tool_calls"]) == 1 and asst_sh["tool_calls"][0]["function"]["name"] == "write_file"
        assert len(tools_sh) == 1 and "UNKNOWN" in tools_sh[0]["content"]

    # 7. Folding a shared-UID group (u) with another occurrence UID (v) preserves UNKNOWN(u)
    # both with zero receipts and with a genuine receipt for v, all the way through the send path.
    for with_v_receipt in (False, True):
        mixed_fold = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u"},
             "tool_calls": [
                 {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                 {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
             ]},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "v"},
             "tool_calls": [
                 {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
             ]},
            *([{"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "v",
                "content": "read v", _DB_PERSISTED_MARKER: True}] if with_v_receipt else []),
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, mixed_fold, store_read=True)
        built_mf, _ = build_api_messages(
            dummy_agent, mixed_fold, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(mixed_fold) - 1,
        )
        san_mf = sanitize_api_messages(built_mf)
        asst_mf = next(m for m in san_mf if m["role"] == "assistant")
        tools_mf = [m for m in san_mf if m["role"] == "tool"]
        names_mf = [tc["function"]["name"] for tc in asst_mf["tool_calls"]]
        assert "write_file" in names_mf and any("UNKNOWN" in t["content"] for t in tools_mf)
        if with_v_receipt:
            assert len(asst_mf["tool_calls"]) == 2 and len(tools_mf) == 2
            assert any(t["content"] == "read v" for t in tools_mf)
        else:
            assert len(asst_mf["tool_calls"]) == 1 and len(tools_mf) == 1


def test_occurrence_uid_conjunctive_receipt_matching():
    """Verify conjunctive identifier, durable UID, and tool-name consistency on receipt matching."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.turn_context import build_api_messages
    from session_rules.recovery import is_projected_orphan, trailing_tool_run_has_receipt
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()

    # 8. Singleton explicit receipt UID contradiction rejects the wrong receipt and projects UNKNOWN.
    contra_msgs = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "r"},
         "tool_calls": [{"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "r", "content": "read data", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "w"},
         "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "r", "content": "read data", _DB_PERSISTED_MARKER: True},
    ]
    repair_message_sequence(None, contra_msgs, store_read=True)
    assert is_projected_orphan(contra_msgs[-1]) and contra_msgs[-1].get(TOOL_CALL_UID) == "w"
    assert not trailing_tool_run_has_receipt(contra_msgs)

    # 9. Shared-UID batch with a genuine read receipt MUST NOT relabel the read receipt as a
    # completed write (named read_file receipt -> read data + write UNKNOWN; unnamed live receipt ->
    # read_file stays paired with "read data", never relabeled as write_file).
    shared_read_rcpt = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u"},
         "tool_calls": [
             {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
             {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
         ]},
        {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "u", "name": "read_file",
         "content": "read data", _DB_PERSISTED_MARKER: True},
        {"role": "user", "content": "next"},
    ]
    repair_message_sequence(None, shared_read_rcpt, store_read=True)
    built_sr, _ = build_api_messages(
        dummy_agent, shared_read_rcpt, ext_prefetch_cache={}, plugin_user_context="",
        active_system_prompt="sys", current_turn_user_idx=len(shared_read_rcpt) - 1,
    )
    san_sr = sanitize_api_messages(built_sr)
    asst_sr = next(m for m in san_sr if m["role"] == "assistant")
    tools_sr = [m for m in san_sr if m["role"] == "tool"]
    assert len(asst_sr["tool_calls"]) == 2 and len(tools_sr) == 2
    by_id_sr = {tc["id"]: tc["function"]["name"] for tc in asst_sr["tool_calls"]}
    res_by_id_sr = {t["tool_call_id"]: t["content"] for t in tools_sr}
    for tid, fn in by_id_sr.items():
        if fn == "read_file":
            assert res_by_id_sr[tid] == "read data"
        else:
            assert fn == "write_file" and "UNKNOWN" in res_by_id_sr[tid]

    # R22 P2-1: unnamed receipt on mixed-name shared-UID batch MUST NOT falsely satisfy write_file
    # in EITHER call ordering on durable store-read replay (write_file keeps UNKNOWN, never "read data").
    for order in ("write-first", "read-first"):
        w_m = {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}
        r_m = {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        unnamed_mixed = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u"},
             "tool_calls": [w_m, r_m] if order == "write-first" else [r_m, w_m]},
            {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "u",
             "content": "read data", _DB_PERSISTED_MARKER: True},
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, unnamed_mixed, store_read=True)
        built_um, _ = build_api_messages(
            dummy_agent, unnamed_mixed, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(unnamed_mixed) - 1,
        )
        san_um = sanitize_api_messages(built_um)
        asst_um = next(m for m in san_um if m["role"] == "assistant")
        tools_um = [m for m in san_um if m["role"] == "tool"]
        assert len(asst_um["tool_calls"]) == 1 and asst_um["tool_calls"][0]["function"]["name"] == "write_file"
        assert len(tools_um) == 1 and "UNKNOWN" in tools_um[0]["content"]

    # 10. Distinct UIDs with differing secondary aliases (fc_a vs fc_b) preserve BOTH
    # write_file -> UNKNOWN AND read_file -> genuine receipt in BOTH assistant orderings.
    for order in ("write-first", "read-first"):
        w_fc = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u"},
                "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_a",
                                "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
        r_fc = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "v"},
                "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_b",
                                "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
        raw_fc = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            *([w_fc, r_fc] if order == "write-first" else [r_fc, w_fc]),
            {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "v",
             "content": "read data", _DB_PERSISTED_MARKER: True},
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, raw_fc, store_read=True)
        built_fc, _ = build_api_messages(
            dummy_agent, raw_fc, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(raw_fc) - 1,
        )
        san_fc = sanitize_api_messages(built_fc)
        asst_fc = next(m for m in san_fc if m["role"] == "assistant")
        tools_fc = [m for m in san_fc if m["role"] == "tool"]
        assert len(asst_fc["tool_calls"]) == 2 and len(tools_fc) == 2
        assert any("UNKNOWN" in t["content"] for t in tools_fc)
        assert any(t["content"] == "read data" for t in tools_fc)

    # 11. R18 P2-1: inferred UID pointing at write_file with contradictory tool_name="read_file"
    # MUST fail closed (reject the contradictory receipt, project UNKNOWN for write_file).
    inferred_contra = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "r"},
         "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_r",
                         "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "w"},
         "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_w",
                         "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "same", "tool_name": "read_file", TOOL_CALL_UID: "w",
         "content": "read data", _DB_PERSISTED_MARKER: True},
        {"role": "user", "content": "next"},
    ]
    repair_message_sequence(None, inferred_contra, store_read=True)
    ic_tools = [m for m in inferred_contra if m["role"] == "tool"]
    assert len(ic_tools) == 1 and is_projected_orphan(ic_tools[0]) and ic_tools[0].get(TOOL_CALL_UID) == "w"

    # 12. R18 P2-2: valid composite receipt ("same|fc_r" or "same|fc_w") with reused primary ID
    # and matching occurrence UID survives in BOTH assistant orderings (for both read and write).
    for order in ("write-first", "read-first"):
        for target in ("read", "write"):
            w_c = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "w"},
                   "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_w",
                                   "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]}
            r_c = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "r"},
                   "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_r",
                                   "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
            rcpt = (
                {"role": "tool", "tool_call_id": "same|fc_r", TOOL_CALL_UID: "r",
                 "content": "read data", _DB_PERSISTED_MARKER: True}
                if target == "read" else
                {"role": "tool", "tool_call_id": "same|fc_w", TOOL_CALL_UID: "w",
                 "content": "wrote ok", _DB_PERSISTED_MARKER: True}
            )
            comp_msgs = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                *([w_c, r_c] if order == "write-first" else [r_c, w_c]),
                rcpt,
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, comp_msgs, store_read=True)
            ct = [m for m in comp_msgs if m["role"] == "tool"]
            if target == "read":
                assert len(ct) == 2
                assert any(is_projected_orphan(m) and m.get(TOOL_CALL_UID) == "w" for m in ct)
                assert any(not is_projected_orphan(m) and m["content"] == "read data" for m in ct)
            else:
                assert len(ct) == 1 and not is_projected_orphan(ct[0]) and ct[0]["content"] == "wrote ok"

    # 13. R18 P2-3: explicit tool_name NEVER bypasses cross-call composite or shared secondary alias rejection.
    for bad_id, call_a_item, call_b_item in (
        ("call_a|fc_b", "fc_a", "fc_b"),
        ("fc_b", "fc_b", "fc_b"),
    ):
        for bad_uid in ("u", "v"):
            ambig_named = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 TOOL_CALL_UIDS: {"call_a": "u", "call_b": "v"},
                 "tool_calls": [
                     {"id": "call_a", "call_id": "call_a", "response_item_id": call_a_item,
                      "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
                     {"id": "call_b", "call_id": "call_b", "response_item_id": call_b_item,
                      "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                 ]},
                {"role": "tool", "tool_call_id": bad_id, "tool_name": "write_file",
                 TOOL_CALL_UID: bad_uid, "content": "spoof", _DB_PERSISTED_MARKER: True},
            ]
            repair_message_sequence(None, ambig_named, store_read=True)
            an_tools = [m for m in ambig_named if m["role"] == "tool"]
            assert len(an_tools) == 1 and is_projected_orphan(an_tools[0])
            assert not trailing_tool_run_has_receipt(ambig_named)

    # 14. R19 P2-1: singleton contradictory composite ("same|fc_other" or "other|fc_w") is rejected
    # when the call's secondary alias is known, while legacy calls without secondary metadata stay compatible.
    for bad_comp in ("same|fc_other", "other|fc_w"):
        sing_bad = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "w"},
             "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_w",
                             "type": "function", "function": {"name": "write_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": bad_comp, "tool_name": "write_file",
             TOOL_CALL_UID: "w", "content": "spoof", _DB_PERSISTED_MARKER: True},
        ]
        repair_message_sequence(None, sing_bad, store_read=True)
        sb_tools = [m for m in sing_bad if m["role"] == "tool"]
        assert len(sb_tools) == 1 and is_projected_orphan(sb_tools[0])
        assert not trailing_tool_run_has_receipt(sing_bad)

    # 15. R19 P2-2: resolve_tool_call_uid deterministically resolves composite "same|fc_w" to "w"
    # even after a later assistant shadows "same" -> "r" (no hash-order dependence).
    from session_rules.turns import index_tool_call_uids, resolve_tool_call_uid
    uid_idx: dict[str, str] = {}
    index_tool_call_uids(uid_idx, {
        "role": "assistant", TOOL_CALL_UIDS: {"same": "w"},
        "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_w",
                        "type": "function", "function": {"name": "write_file", "arguments": "{}"}}],
    })
    index_tool_call_uids(uid_idx, {
        "role": "assistant", TOOL_CALL_UIDS: {"same": "r"},
        "tool_calls": [{"id": "same", "call_id": "same", "response_item_id": "fc_r",
                        "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
    })
    assert resolve_tool_call_uid(uid_idx, "same|fc_w") == "w"
    assert resolve_tool_call_uid(uid_idx, "same|fc_r") == "r"

    # 16. R19 P2-3: shared-UID batch with distinct secondary aliases and unnamed composite/item-only
    # read receipt preserves BOTH write_file -> UNKNOWN AND read_file -> DATA in BOTH call orderings.
    for order in ("write-first", "read-first"):
        for rcpt_id in ("same|fc_r", "fc_r"):
            w_tc = {"id": "same", "call_id": "same", "response_item_id": "fc_w",
                    "type": "function", "function": {"name": "write_file", "arguments": "{}"}}
            r_tc = {"id": "same", "call_id": "same", "response_item_id": "fc_r",
                    "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            sh_alias = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u"},
                 "tool_calls": [w_tc, r_tc] if order == "write-first" else [r_tc, w_tc]},
                {"role": "tool", "tool_call_id": rcpt_id, TOOL_CALL_UID: "u",
                 "content": "DATA", _DB_PERSISTED_MARKER: True},
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, sh_alias, store_read=True)
            built_sa, _ = build_api_messages(
                dummy_agent, sh_alias, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(sh_alias) - 1,
            )
            san_sa = sanitize_api_messages(built_sa)
            asst_sa = next(m for m in san_sa if m["role"] == "assistant")
            tools_sa = [m for m in san_sa if m["role"] == "tool"]
            assert len(asst_sa["tool_calls"]) == 2 and len(tools_sa) == 2
            assert any("UNKNOWN" in t["content"] for t in tools_sa)
            assert any(t["content"] == "DATA" for t in tools_sa)


def test_occurrence_uid_secondary_item_representations_and_legacy_cross_composite():
    """Verify secondary-item notice identity across all supported spellings and legacy composite rejection."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.turn_context import build_api_messages
    from session_rules.recovery import is_projected_orphan, trailing_tool_run_has_receipt
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()

    # 17. R20 P2-1 + R21 P2-1: same-name shared-UID calls with distinct secondary items across ALL
    # supported representations (response_item_id, composite id, call_id+id, mixed metadata on A only)
    # keep exact per-occurrence pairing (path=a -> DATA, path=b -> UNKNOWN) in BOTH call orderings.
    rep_pairs = (
        (
            {"id": "same", "call_id": "same", "response_item_id": "fc_a",
             "type": "function", "function": {"name": "write_file", "arguments": '{"path": "a"}'}},
            {"id": "same", "call_id": "same", "response_item_id": "fc_b",
             "type": "function", "function": {"name": "write_file", "arguments": '{"path": "b"}'}},
        ),
        (
            {"id": "same|fc_a", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "a"}'}},
            {"id": "same|fc_b", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "b"}'}},
        ),
        (
            {"id": "fc_a", "call_id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "a"}'}},
            {"id": "fc_b", "call_id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "b"}'}},
        ),
        (
            {"id": "same", "call_id": "same", "response_item_id": "fc_a",
             "type": "function", "function": {"name": "write_file", "arguments": '{"path": "a"}'}},
            {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "b"}'}},
        ),
    )
    for wa, wb in rep_pairs:
        for order in ("a-first", "b-first"):
            tcs_ab = [wa, wb] if order == "a-first" else [wb, wa]
            for rcpt_id in ("same|fc_a", "fc_a", None):
                msgs_ab = [
                    {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                    {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                     TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": tcs_ab},
                    *([{"role": "tool", "tool_call_id": rcpt_id, TOOL_CALL_UID: "u",
                        "content": "DATA", _DB_PERSISTED_MARKER: True}] if rcpt_id else []),
                    {"role": "user", "content": "next"},
                ]
                repair_message_sequence(None, msgs_ab, store_read=True)
                built_ab, _ = build_api_messages(
                    dummy_agent, msgs_ab, ext_prefetch_cache={}, plugin_user_context="",
                    active_system_prompt="sys", current_turn_user_idx=len(msgs_ab) - 1,
                )
                san_ab = sanitize_api_messages(built_ab)
                asst_ab = next(m for m in san_ab if m["role"] == "assistant")
                tools_ab = [m for m in san_ab if m["role"] == "tool"]
                assert len(asst_ab["tool_calls"]) == 2 and len(tools_ab) == 2
                for tc, tool_msg in zip(asst_ab["tool_calls"], tools_ab):
                    content = tool_msg["content"]
                    if '"a"' in tc["function"]["arguments"] and rcpt_id is not None:
                        assert content == "DATA"
                    else:
                        assert "UNKNOWN" in content

    # 18. R20 P2-2: legacy call without secondary metadata rejects composite whose right-hand item
    # belongs to another call in the same batch ("call_a|fc_b" when read_file owns fc_b).
    legacy_cross = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
         TOOL_CALL_UIDS: {"call_a": "u", "call_b": "v"},
         "tool_calls": [
             {"id": "call_a", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
             {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
              "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
         ]},
        {"role": "tool", "tool_call_id": "call_a|fc_b", "tool_name": "write_file",
         TOOL_CALL_UID: "u", "content": "DATA", _DB_PERSISTED_MARKER: True},
    ]
    repair_message_sequence(None, legacy_cross, store_read=True)
    lc_tools = [m for m in legacy_cross if m["role"] == "tool"]
    assert len(lc_tools) == 1 and is_projected_orphan(lc_tools[0])
    assert not trailing_tool_run_has_receipt(legacy_cross)

    # 19. R22 P1-1 + R23 P1-1: deferred tool_call bridge receipts carry the underlying tool name
    # across ALL normalize_tool_call_entries shapes (legacy name, JSON-string calls, single-object
    # calls, whitespace-padded name), and calls takes precedence over top-level name.
    bridge_arg_forms = (
        '{"name": "mcp__github__create_issue", "arguments": {"title": "Bug"}}',
        '{"calls": "[{\\"name\\": \\"mcp__github__create_issue\\", \\"arguments\\": {\\"title\\": \\"Bug\\"}}]"}',
        '{"calls": {"name": "mcp__github__create_issue", "arguments": {"title": "Bug"}}}',
        '{"name": "  mcp__github__create_issue  ", "arguments": {"title": "Bug"}}',
    )
    for raw_args in bridge_arg_forms:
        bridge_tc = {
            "id": "call_b1", "type": "function",
            "function": {"name": "tool_call", "arguments": raw_args},
        }
        for store_read_flag in (False, True):
            bridge_ok = [
                {"role": "user", "content": "file an issue", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 TOOL_CALL_UIDS: {"call_b1": "u_b1"}, "tool_calls": [bridge_tc]},
                {"role": "tool", "tool_call_id": "call_b1", TOOL_CALL_UID: "u_b1",
                 "tool_name": "mcp__github__create_issue", "content": "created issue 42",
                 _DB_PERSISTED_MARKER: True},
            ]
            repair_message_sequence(None, bridge_ok, store_read=store_read_flag)
            assert [m["role"] for m in bridge_ok] == ["user", "assistant", "tool"]
            assert bridge_ok[2]["content"] == "created issue 42" and not is_projected_orphan(bridge_ok[2])
            assert trailing_tool_run_has_receipt(bridge_ok)

    # Precedence negative control: when both name="read_file" and calls=[mcp__github__create_issue]
    # exist, calls wins (so an unrelated read_file receipt MUST be rejected).
    bridge_prec = {
        "id": "call_b1", "type": "function",
        "function": {
            "name": "tool_call",
            "arguments": '{"name": "read_file", "calls": [{"name": "mcp__github__create_issue", "arguments": {}}]}',
        },
    }
    bridge_bad = [
        {"role": "user", "content": "file an issue", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
         TOOL_CALL_UIDS: {"call_b1": "u_b1"}, "tool_calls": [bridge_prec]},
        {"role": "tool", "tool_call_id": "call_b1", TOOL_CALL_UID: "u_b1",
         "tool_name": "read_file", "content": "wrong tool", _DB_PERSISTED_MARKER: True},
    ]
    repair_message_sequence(None, bridge_bad, store_read=True)
    bb_tools = [m for m in bridge_bad if m["role"] == "tool"]
    assert len(bb_tools) == 1 and is_projected_orphan(bb_tools[0])
    assert not trailing_tool_run_has_receipt(bridge_bad)


def test_bridged_target_ownership_and_stale_projection_precedence():
    """Verify overlapping bridged target ownership, composite rejection, and real-over-projected precedence."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.turn_context import build_api_messages
    from session_rules.recovery import is_projected_orphan, trailing_tool_run_has_receipt
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()

    # 20. R23 P2-1 + R24 P2-1: single-target AND multi-target bridged tool_call siblings sharing
    # (id="same", UID="u") with a genuine receipt for close_issue MUST keep sibling -> UNKNOWN and
    # close_issue -> DATA in BOTH call orderings and under BOTH store_read=True and store_read=False.
    tc_create_single = {
        "id": "same", "type": "function",
        "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "mcp__github__create_issue", "arguments": {}}]}'},
    }
    tc_create_multi = {
        "id": "same", "type": "function",
        "function": {
            "name": "tool_call",
            "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__update_issue", "arguments": {}}]}',
        },
    }
    tc_close = {
        "id": "same", "type": "function",
        "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "mcp__github__close_issue", "arguments": {}}]}'},
    }
    for tc_other in (tc_create_single, tc_create_multi):
        for order in ("other-first", "close-first"):
            tcs_br = [tc_other, tc_close] if order == "other-first" else [tc_close, tc_other]
            for sr_flag in (False, True):
                msgs_br = [
                    {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                    {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                     TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": tcs_br},
                    {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "u",
                     "tool_name": "mcp__github__close_issue", "content": "DATA", _DB_PERSISTED_MARKER: True},
                    {"role": "user", "content": "next"},
                ]
                repair_message_sequence(None, msgs_br, store_read=sr_flag)
                built_br, _ = build_api_messages(
                    dummy_agent, msgs_br, ext_prefetch_cache={}, plugin_user_context="",
                    active_system_prompt="sys", current_turn_user_idx=len(msgs_br) - 1,
                )
                san_br = sanitize_api_messages(built_br)
                asst_br = next(m for m in san_br if m["role"] == "assistant")
                tools_br = [m for m in san_br if m["role"] == "tool"]
                assert len(asst_br["tool_calls"]) == 2 and len(tools_br) == 2
                for tc, tool_msg in zip(asst_br["tool_calls"], tools_br):
                    if "close_issue" in tc["function"]["arguments"]:
                        assert tool_msg["content"] == "DATA"
                    else:
                        assert "UNKNOWN" in tool_msg["content"]

    # 21. R24 P2-2 + R25 P2-2: ordered composite validation accepts primary|secondary ("same|fc_a")
    # and rejects reversed ("fc_a|same"), repeated ("same|same", "fc_a|fc_a"), mismatched
    # ("same|fc_other"), AND multi-delimiter legacy composites ("call_a|other|fc_b", "call_a||fc_b",
    # "call_a|fc_b|other").
    for bad_multi in ("call_a|other|fc_b", "call_a||fc_b", "call_a|fc_b|other"):
        multi_msgs = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
             TOOL_CALL_UIDS: {"call_a": "u", "call_b": "v"},
             "tool_calls": [
                 {"id": "call_a", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},
                 {"id": "call_b", "call_id": "call_b", "response_item_id": "fc_b",
                  "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
             ]},
            {"role": "tool", "tool_call_id": bad_multi, TOOL_CALL_UID: "u",
             "content": "DATA", _DB_PERSISTED_MARKER: True},
        ]
        repair_message_sequence(None, multi_msgs, store_read=True)
        m_tools = [m for m in multi_msgs if m["role"] == "tool"]
        assert len(m_tools) == 1 and is_projected_orphan(m_tools[0])
        assert not trailing_tool_run_has_receipt(multi_msgs)

    # 22. R25 P2-1: overlapping bridged target sets ([create] vs [create, update]) sharing
    # (id="same", UID="u") with genuine update -> DATA receipt preserve A -> UNKNOWN, B -> DATA
    # in BOTH call orderings and BOTH store_read modes, with _projected_call_names stripped on wire.
    tc_sub = {
        "id": "same", "type": "function",
        "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}]}'},
    }
    tc_sup = {
        "id": "same", "type": "function",
        "function": {
            "name": "tool_call",
            "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__update_issue", "arguments": {}}]}',
        },
    }
    for order in ("sub-first", "sup-first"):
        tcs_ov = [tc_sub, tc_sup] if order == "sub-first" else [tc_sup, tc_sub]
        for sr_flag in (False, True):
            msgs_ov = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": tcs_ov},
                {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "u",
                 "tool_name": "connectors__github__update_issue", "content": "DATA", _DB_PERSISTED_MARKER: True},
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, msgs_ov, store_read=sr_flag)
            built_ov, _ = build_api_messages(
                dummy_agent, msgs_ov, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs_ov) - 1,
            )
            assert all("_projected_call_names" not in m for m in built_ov)
            san_ov = sanitize_api_messages(built_ov)
            asst_ov = next(m for m in san_ov if m["role"] == "assistant")
            tools_ov = [m for m in san_ov if m["role"] == "tool"]
            assert len(asst_ov["tool_calls"]) == 2 and len(tools_ov) == 2
            for tc, tool_msg in zip(asst_ov["tool_calls"], tools_ov):
                if "update_issue" in tc["function"]["arguments"]:
                    assert tool_msg["content"] == "DATA"
                else:
                    assert "UNKNOWN" in tool_msg["content"]
    comp_tc = {
        "id": "same", "call_id": "same", "response_item_id": "fc_a",
        "type": "function", "function": {"name": "write_file", "arguments": "{}"},
    }
    for bad_comp in ("same|fc_other", "fc_a|same", "same|same", "fc_a|fc_a"):
        bad_msgs = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
             TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": [comp_tc]},
            {"role": "tool", "tool_call_id": bad_comp, TOOL_CALL_UID: "u",
             "content": "DATA", _DB_PERSISTED_MARKER: True},
        ]
        repair_message_sequence(None, bad_msgs, store_read=True)
        b_tools = [m for m in bad_msgs if m["role"] == "tool"]
        assert len(b_tools) == 1 and is_projected_orphan(b_tools[0])
        assert not trailing_tool_run_has_receipt(bad_msgs)
    good_msgs = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
         TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": [comp_tc]},
        {"role": "tool", "tool_call_id": "same|fc_a", TOOL_CALL_UID: "u",
         "content": "DATA", _DB_PERSISTED_MARKER: True},
    ]
    repair_message_sequence(None, good_msgs, store_read=True)
    assert good_msgs[2]["content"] == "DATA" and not is_projected_orphan(good_msgs[2])
    assert trailing_tool_run_has_receipt(good_msgs)

    # 23. R26 P2-1 (3-call bridge with unrelated C + zero-receipt [create],[create,update],[update]).
    tc_a3 = {
        "id": "same", "type": "function",
        "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__close_issue", "arguments": {}}]}'},
    }
    tc_b3 = {
        "id": "same", "type": "function",
        "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__update_issue", "arguments": {}}, {"name": "connectors__github__delete_issue", "arguments": {}}]}'},
    }
    tc_c3 = {
        "id": "other", "type": "function",
        "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__update_issue", "arguments": {}}, {"name": "connectors__github__delete_issue", "arguments": {}}]}'},
    }
    for order in ("a-first", "b-first"):
        tcs_3 = [tc_a3, tc_b3, tc_c3] if order == "a-first" else [tc_b3, tc_a3, tc_c3]
        for sr_flag in (False, True):
            msgs_3 = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 TOOL_CALL_UIDS: {"same": "u", "other": "v"}, "tool_calls": tcs_3},
                {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "u",
                 "tool_name": "connectors__github__close_issue", "content": "DATA", _DB_PERSISTED_MARKER: True},
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, msgs_3, store_read=sr_flag)
            built_3, _ = build_api_messages(
                dummy_agent, msgs_3, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs_3) - 1,
            )
            san_3 = sanitize_api_messages(built_3)
            asst_3 = next(m for m in san_3 if m["role"] == "assistant")
            tools_3 = [m for m in san_3 if m["role"] == "tool"]
            assert len(asst_3["tool_calls"]) == 3 and len(tools_3) == 3
            for tc, tool_msg in zip(asst_3["tool_calls"], tools_3):
                if "close_issue" in tc["function"]["arguments"]:
                    assert tool_msg["content"] == "DATA"
                else:
                    assert "UNKNOWN" in tool_msg["content"]

    tc_z1 = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}]}'}}
    tc_z2 = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__update_issue", "arguments": {}}]}'}}
    tc_z3 = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__update_issue", "arguments": {}}]}'}}
    msgs_z = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
         TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": [tc_z1, tc_z2, tc_z3]},
        {"role": "user", "content": "next"},
    ]
    repair_message_sequence(None, msgs_z, store_read=True)
    built_z, _ = build_api_messages(
        dummy_agent, msgs_z, ext_prefetch_cache={}, plugin_user_context="",
        active_system_prompt="sys", current_turn_user_idx=len(msgs_z) - 1,
    )
    san_z = sanitize_api_messages(built_z)
    asst_z = next(m for m in san_z if m["role"] == "assistant")
    tools_z = [m for m in san_z if m["role"] == "tool"]
    assert len(asst_z["tool_calls"]) == 3 and len(tools_z) == 3
    assert all("UNKNOWN" in t["content"] for t in tools_z)

    # 24. R26 P2-2: genuine receipt always replaces a stale projected UNKNOWN in BOTH orders
    # and under BOTH store_read modes and repeated repair.
    w_single = {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}
    for order in ("unknown-first", "data-first"):
        for sr_flag in (False, True):
            msgs_s = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 TOOL_CALL_UIDS: {"c1": "u1"}, "tool_calls": [w_single]},
            ]
            repair_message_sequence(None, msgs_s, store_read=True)
            assert len(msgs_s) == 3 and is_projected_orphan(msgs_s[2])
            real_row = {"role": "tool", "tool_call_id": "c1", TOOL_CALL_UID: "u1",
                        "tool_name": "write_file", "content": "DATA", _DB_PERSISTED_MARKER: True}
            if order == "unknown-first":
                msgs_s.append(real_row)
            else:
                msgs_s.insert(2, real_row)
            repair_message_sequence(None, msgs_s, store_read=sr_flag)
            repair_message_sequence(None, msgs_s, store_read=sr_flag)
            s_tools = [m for m in msgs_s if m["role"] == "tool"]
            assert len(s_tools) == 1 and s_tools[0]["content"] == "DATA" and not is_projected_orphan(s_tools[0])
            assert trailing_tool_run_has_receipt(msgs_s)
            # R27 P2-2: dropping a synthetic UNKNOWN must NEVER attach phantom durable coverage
            # (_unnamed_durable_rows / _retired_durable_rows) to any survivor.
            assert all("_unnamed_durable_rows" not in m and "_retired_durable_rows" not in m for m in msgs_s)

    # 25. R27 P2-1: 4-call overlapping zero-receipt bridge ([create], [update], [create, close],
    # [create, update]) sharing (id="same", UID="u") preserves all 4 calls + 4 UNKNOWN warnings
    # across store-read repair, repeated repair, and wire aliasing.
    tc_4a = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}]}'}}
    tc_4b = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__update_issue", "arguments": {}}]}'}}
    tc_4c = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__close_issue", "arguments": {}}]}'}}
    tc_4d = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__update_issue", "arguments": {}}]}'}}
    msgs_4 = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
         TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": [tc_4a, tc_4b, tc_4c, tc_4d]},
        {"role": "user", "content": "next"},
    ]
    repair_message_sequence(None, msgs_4, store_read=True)
    repair_message_sequence(None, msgs_4, store_read=True)
    built_4, _ = build_api_messages(
        dummy_agent, msgs_4, ext_prefetch_cache={}, plugin_user_context="",
        active_system_prompt="sys", current_turn_user_idx=len(msgs_4) - 1,
    )
    san_4 = sanitize_api_messages(built_4)
    asst_4 = next(m for m in san_4 if m["role"] == "assistant")
    tools_4 = [m for m in san_4 if m["role"] == "tool"]
    assert len(asst_4["tool_calls"]) == 4 and len(tools_4) == 4
    assert all("UNKNOWN" in t["content"] for t in tools_4)


def test_duplicate_ownership_groups_and_uidless_secondary_ids():
    """Verify R28 P2-1 (duplicate group vertices) and R28 P2-2 (legacy UID-less secondary IDs)."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.turn_context import build_api_messages
    from session_rules.turns import TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()

    # 26. R28 P2-1: duplicate [create],[create],[create,update],[update] sharing (same, u)
    # preserves all three distinct target sets with UNKNOWN coverage across repeated repair & send.
    tc_c = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}]}'}}
    tc_cu = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__update_issue", "arguments": {}}]}'}}
    tc_u = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__update_issue", "arguments": {}}]}'}}
    msgs_dup = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
         TOOL_CALL_UIDS: {"same": "u"}, "tool_calls": [tc_c, dict(tc_c), tc_cu, tc_u]},
        {"role": "user", "content": "next"},
    ]
    for _ in range(2):
        repair_message_sequence(None, msgs_dup, store_read=True)
        built_dup, _ = build_api_messages(
            dummy_agent, msgs_dup, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(msgs_dup) - 1,
        )
        san_dup = sanitize_api_messages(built_dup)
        asst_dup = next(m for m in san_dup if m["role"] == "assistant")
        tools_dup = [m for m in san_dup if m["role"] == "tool"]
        arg_sets = {tc["function"]["arguments"] for tc in asst_dup["tool_calls"]}
        assert {tc_c["function"]["arguments"], tc_cu["function"]["arguments"], tc_u["function"]["arguments"]} <= arg_sets
        assert len(asst_dup["tool_calls"]) == len(tools_dup) and all("UNKNOWN" in t["content"] for t in tools_dup)

    # 27. R28 P2-2: legacy durable calls WITHOUT _tool_call_uids but WITH unique response_item_id
    # ("fc_write" vs "fc_read") preserve write_file -> UNKNOWN both with zero receipts and with fc_read receipt.
    w_leg = {"id": "same", "call_id": "same", "response_item_id": "fc_write",
             "type": "function", "function": {"name": "write_file", "arguments": '{"path": "x"}'}}
    r_leg = {"id": "same", "call_id": "same", "response_item_id": "fc_read",
             "type": "function", "function": {"name": "read_file", "arguments": '{"path": "y"}'}}
    for with_read in (False, True):
        msgs_leg = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": [w_leg, r_leg]},
            *([{"role": "tool", "tool_call_id": "fc_read", "content": "DATA", _DB_PERSISTED_MARKER: True}] if with_read else []),
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, msgs_leg, store_read=True)
        built_leg, _ = build_api_messages(
            dummy_agent, msgs_leg, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(msgs_leg) - 1,
        )
        san_leg = sanitize_api_messages(built_leg)
        asst_leg = next(m for m in san_leg if m["role"] == "assistant")
        tools_leg = [m for m in san_leg if m["role"] == "tool"]
        expected_n = 2 if with_read else 1
        assert len(asst_leg["tool_calls"]) == expected_n and len(tools_leg) == expected_n
        for tc, tool_msg in zip(asst_leg["tool_calls"], tools_leg):
            assert tc["id"] == tool_msg["tool_call_id"]
            if tc["function"]["name"] == "write_file":
                assert "UNKNOWN" in tool_msg["content"]
            else:
                assert tool_msg["content"] == "DATA"
        # R29 P2-3: verify exact serialized call/result ID equality through ChatCompletionsTransport.
        from agent.transports.chat_completions import ChatCompletionsTransport
        wire = ChatCompletionsTransport().convert_messages(san_leg, provider="openai")
        wire_asst = next(m for m in wire if m["role"] == "assistant")
        wire_tools = [m for m in wire if m["role"] == "tool"]
        assert [tc["id"] for tc in wire_asst["tool_calls"]] == [t["tool_call_id"] for t in wire_tools]

    # 28. R29 P2-1: duplicate UID-less ownership groups [write(same,fc_write), write(same,fc_write),
    # read(same,fc_read)] retain write_file -> UNKNOWN with zero receipts AND with fc_read -> DATA.
    for with_read in (False, True):
        msgs_dleg = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
             "tool_calls": [w_leg, dict(w_leg), r_leg]},
            *([{"role": "tool", "tool_call_id": "fc_read", "content": "DATA", _DB_PERSISTED_MARKER: True}] if with_read else []),
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, msgs_dleg, store_read=True)
        repair_message_sequence(None, msgs_dleg, store_read=True)
        built_dleg, _ = build_api_messages(
            dummy_agent, msgs_dleg, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(msgs_dleg) - 1,
        )
        san_dleg = sanitize_api_messages(built_dleg)
        asst_dleg = next(m for m in san_dleg if m["role"] == "assistant")
        tools_dleg = [m for m in san_dleg if m["role"] == "tool"]
        assert [tc["id"] for tc in asst_dleg["tool_calls"]] == [t["tool_call_id"] for t in tools_dleg]
        assert any(tc["function"]["name"] == "write_file" and "UNKNOWN" in t["content"]
                   for tc, t in zip(asst_dleg["tool_calls"], tools_dleg))
        if with_read:
            assert any(tc["function"]["name"] == "read_file" and t["content"] == "DATA"
                       for tc, t in zip(asst_dleg["tool_calls"], tools_dleg))

    # 29. R29 P2-2: mixed secondary metadata without UIDs (write(same, fc_write) + read(same)) with
    # named read_file receipt preserves BOTH calls and exact wire IDs in BOTH call orders.
    r_bare = {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "z"}'}}
    for order in ("write-first", "read-first"):
        msgs_mix = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
             "tool_calls": [w_leg, r_bare] if order == "write-first" else [r_bare, w_leg]},
            {"role": "tool", "tool_call_id": "same", "tool_name": "read_file",
             "content": "DATA", _DB_PERSISTED_MARKER: True},
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, msgs_mix, store_read=True)
        built_mix, _ = build_api_messages(
            dummy_agent, msgs_mix, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(msgs_mix) - 1,
        )
        san_mix = sanitize_api_messages(built_mix)
        asst_mix = next(m for m in san_mix if m["role"] == "assistant")
        tools_mix = [m for m in san_mix if m["role"] == "tool"]
        assert len(asst_mix["tool_calls"]) == 2 and len(tools_mix) == 2
        assert [tc["id"] for tc in asst_mix["tool_calls"]] == [t["tool_call_id"] for t in tools_mix]
        for tc, tool_msg in zip(asst_mix["tool_calls"], tools_mix):
            if tc["function"]["name"] == "write_file":
                assert "UNKNOWN" in tool_msg["content"]
            else:
                assert tool_msg["content"] == "DATA"

    # 30. Opus Lens 2 blocker: legacy tool-name aliases (process -> process_manage, cronjob ->
    # cronjob_manage, todo -> todo_list) retain genuine receipts under both store_read=False and True.
    for old_name, canon_name in (("process", "process_manage"), ("cronjob", "cronjob_manage"), ("todo", "todo_list")):
        for sr_flag in (False, True):
            alias_msgs = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 "tool_calls": [{"id": "c1", "type": "function", "function": {"name": old_name, "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "tool_name": canon_name,
                 "content": "REAL", _DB_PERSISTED_MARKER: True},
            ]
            repair_message_sequence(None, alias_msgs, store_read=sr_flag)
            assert [m["role"] for m in alias_msgs] == ["user", "assistant", "tool"]
            assert alias_msgs[2]["content"] == "REAL"


def test_transport_wire_id_pairing_and_legacy_ambiguity():
    """Verify R30/R31/R32 wire-ID parity across Chat Completions and Codex Responses + UID-less ambiguity."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from session_rules.turns import _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()
    w_leg = {"id": "same", "call_id": "same", "response_item_id": "fc_write",
             "type": "function", "function": {"name": "write_file", "arguments": '{"path": "x"}'}}
    r_leg = {"id": "same", "call_id": "same", "response_item_id": "fc_read",
             "type": "function", "function": {"name": "read_file", "arguments": '{"path": "y"}'}}
    w_bare = {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "b"}'}}
    r_bare = {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "z"}'}}

    # 31. R30 P2-1 + P2-2 + P2-3: mirrored mixed metadata (write(same) + read(same, fc_read)),
    # reversed call order with secondary receipt (read(same, fc_read) + write(same, fc_write)),
    # and singleton composite/split call IDs all preserve UNKNOWN + exact ChatCompletions ID equality.
    for order in ("write-first", "read-first"):
        for with_read in (False, True):
            msgs_m2 = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 "tool_calls": [w_bare, r_leg] if order == "write-first" else [r_leg, w_bare]},
                *([{"role": "tool", "tool_call_id": "fc_read", "content": "DATA", _DB_PERSISTED_MARKER: True}] if with_read else []),
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, msgs_m2, store_read=True)
            built_m2, _ = build_api_messages(
                dummy_agent, msgs_m2, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs_m2) - 1,
            )
            san_m2 = sanitize_api_messages(built_m2)
            wire_m2 = ChatCompletionsTransport().convert_messages(san_m2, provider="openai")
            wa_m2 = next(m for m in wire_m2 if m["role"] == "assistant")
            wt_m2 = [m for m in wire_m2 if m["role"] == "tool"]
            expected_n = 2 if with_read else 1
            assert len(wa_m2["tool_calls"]) == expected_n and len(wt_m2) == expected_n
            assert [tc["id"] for tc in wa_m2["tool_calls"]] == [t["tool_call_id"] for t in wt_m2]
            assert any(tc["function"]["name"] == "write_file" and "UNKNOWN" in t["content"]
                       for tc, t in zip(wa_m2["tool_calls"], wt_m2))

    # R30 P2-2: reversed order [read(same, fc_read), write(same, fc_write)] with fc_read -> DATA.
    msgs_rev = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": [r_leg, w_leg]},
        {"role": "tool", "tool_call_id": "fc_read", "content": "DATA", _DB_PERSISTED_MARKER: True},
        {"role": "user", "content": "next"},
    ]
    repair_message_sequence(None, msgs_rev, store_read=True)
    built_rev, _ = build_api_messages(
        dummy_agent, msgs_rev, ext_prefetch_cache={}, plugin_user_context="",
        active_system_prompt="sys", current_turn_user_idx=len(msgs_rev) - 1,
    )
    wire_rev = ChatCompletionsTransport().convert_messages(sanitize_api_messages(built_rev), provider="openai")
    wa_rev = next(m for m in wire_rev if m["role"] == "assistant")
    wt_rev = [m for m in wire_rev if m["role"] == "tool"]
    assert [tc["id"] for tc in wa_rev["tool_calls"]] == [t["tool_call_id"] for t in wt_rev]

    # R30 P2-3 + R31 P2-1: singleton composite id="same|fc_write" and split id="fc_write",
    # call_id="call_original" produce exact pairing equality on BOTH Chat Completions AND Responses
    # (for both projected UNKNOWN and genuine DATA receipts).
    for single_tc, r_ids in (
        ({"id": "same|fc_write", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}, (None, "same|fc_write", "fc_write")),
        ({"id": "fc_write", "call_id": "call_original", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}, (None, "call_original", "fc_write")),
        ({"id": "same", "call_id": "same", "response_item_id": "fc_write", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}, ("same|fc_write",)),
    ):
        for rid in r_ids:
            receipt = {"role": "tool", "tool_call_id": rid, "content": "DATA", _DB_PERSISTED_MARKER: True} if rid else None
            msgs_s1 = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": [single_tc]},
                *([receipt] if receipt else []),
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, msgs_s1, store_read=True)
            built_s1, _ = build_api_messages(
                dummy_agent, msgs_s1, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs_s1) - 1,
            )
            san_s1 = sanitize_api_messages(built_s1)
            wire_s1 = ChatCompletionsTransport().convert_messages(san_s1, provider="openai")
            wa_s1 = next(m for m in wire_s1 if m["role"] == "assistant")
            wt_s1 = [m for m in wire_s1 if m["role"] == "tool"]
            assert [tc["id"] for tc in wa_s1["tool_calls"]] == [t["tool_call_id"] for t in wt_s1]
            resp_items = _chat_messages_to_responses_input(san_s1)
            resp_calls = [it["call_id"] for it in resp_items if it.get("type") == "function_call"]
            resp_outs = [it["call_id"] for it in resp_items if it.get("type") == "function_call_output"]
            assert resp_calls == resp_outs and len(resp_calls) == 1
            if receipt is None:
                assert "UNKNOWN" in wt_s1[0]["content"]
            else:
                assert wt_s1[0]["content"] == "DATA"

    # R31 P2-2 + R32 P2-2: distinct primary IDs sharing secondary response_item_id ("fc_shared")
    # preserve BOTH calls in BOTH orders with BOTH primary ("call_r") and composite ("call_r|fc_shared") receipts.
    w_sh = {"id": "call_w", "call_id": "call_w", "response_item_id": "fc_shared",
            "type": "function", "function": {"name": "write_file", "arguments": '{"path": "w"}'}}
    r_sh = {"id": "call_r", "call_id": "call_r", "response_item_id": "fc_shared",
            "type": "function", "function": {"name": "read_file", "arguments": '{"path": "r"}'}}
    for order in ("write-first", "read-first"):
        for r_tid in ("call_r", "call_r|fc_shared"):
            msgs_sh = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 "tool_calls": [w_sh, r_sh] if order == "write-first" else [r_sh, w_sh]},
                {"role": "tool", "tool_call_id": r_tid, "content": "DATA", _DB_PERSISTED_MARKER: True},
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, msgs_sh, store_read=True)
            built_sh, _ = build_api_messages(
                dummy_agent, msgs_sh, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs_sh) - 1,
            )
            san_sh = sanitize_api_messages(built_sh)
            wire_sh = ChatCompletionsTransport().convert_messages(san_sh, provider="openai")
            wa_sh = next(m for m in wire_sh if m["role"] == "assistant")
            wt_sh = [m for m in wire_sh if m["role"] == "tool"]
            assert len(wa_sh["tool_calls"]) == 2 and len(wt_sh) == 2
            assert [tc["id"] for tc in wa_sh["tool_calls"]] == [t["tool_call_id"] for t in wt_sh]
            resp_sh = _chat_messages_to_responses_input(san_sh)
            assert [it["call_id"] for it in resp_sh if it.get("type") == "function_call"] == [
                it["call_id"] for it in resp_sh if it.get("type") == "function_call_output"
            ]
            assert len([it for it in resp_sh if it.get("type") == "function_call"]) == 2
            for tc, tool_msg in zip(wa_sh["tool_calls"], wt_sh):
                if tc["function"]["name"] == "write_file":
                    assert "UNKNOWN" in tool_msg["content"]
                else:
                    assert tool_msg["content"] == "DATA"

    # R32 P2-3 + R33 P2-1: UID-less mixed-name collision [write_file(same), read_file(same)]
    # preserves write_file -> UNKNOWN with zero receipts, unnamed same -> DATA (never falsely
    # attributing DATA to write_file), and named read_file -> DATA (preserving both calls).
    for order in ("write-first", "read-first"):
        for receipt in (
            None,
            {"role": "tool", "tool_call_id": "same", "content": "DATA", _DB_PERSISTED_MARKER: True},
            {"role": "tool", "tool_call_id": "same", "tool_name": "read_file", "content": "DATA", _DB_PERSISTED_MARKER: True},
        ):
            msgs_amb = [
                {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                 "tool_calls": [w_bare, r_bare] if order == "write-first" else [r_bare, w_bare]},
                *([receipt] if receipt else []),
                {"role": "user", "content": "next"},
            ]
            repair_message_sequence(None, msgs_amb, store_read=True)
            built_amb, _ = build_api_messages(
                dummy_agent, msgs_amb, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs_amb) - 1,
            )
            san_amb = sanitize_api_messages(built_amb)
            wire_amb = ChatCompletionsTransport().convert_messages(san_amb, provider="openai")
            wa_amb = next(m for m in wire_amb if m["role"] == "assistant")
            wt_amb = [m for m in wire_amb if m["role"] == "tool"]
            assert [tc["id"] for tc in wa_amb["tool_calls"]] == [t["tool_call_id"] for t in wt_amb]
            assert any(tc["function"]["name"] == "write_file" and "UNKNOWN" in t["content"]
                       for tc, t in zip(wa_amb["tool_calls"], wt_amb))
            if receipt and receipt.get("tool_name") == "read_file":
                assert len(wa_amb["tool_calls"]) == 2
                assert any(tc["function"]["name"] == "read_file" and t["content"] == "DATA"
                           for tc, t in zip(wa_amb["tool_calls"], wt_amb))
            else:
                assert not any(t["content"] == "DATA" for t in wt_amb)


def test_composite_atomic_disambig_mistral_and_idless_chat_calls():
    """Verify R33 P2-2 (4 composite calls), P2-3 (Mistral Chat parity), and P2-4 (call_id-only Chat calls)."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from session_rules.turns import _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()
    # R33 P2-2: 4 composite calls sharing primary call_a pick atomic secondary IDs (never composite).
    tcs_4 = [
        {"id": f"call_a|fc_{ch}", "type": "function", "function": {"name": "write_file", "arguments": f'{{"p":"{ch}"}}'}}
        for ch in ("w", "x", "y", "z")
    ]
    msgs_4 = [
        {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": tcs_4},
        {"role": "tool", "tool_call_id": "fc_z", "content": "DATA", _DB_PERSISTED_MARKER: True},
        {"role": "user", "content": "next"},
    ]
    repair_message_sequence(None, msgs_4, store_read=True)
    built_4, _ = build_api_messages(
        dummy_agent, msgs_4, ext_prefetch_cache={}, plugin_user_context="",
        active_system_prompt="sys", current_turn_user_idx=len(msgs_4) - 1,
    )
    san_4 = sanitize_api_messages(built_4)
    wire_4 = ChatCompletionsTransport().convert_messages(san_4, provider="openai")
    wa_4 = next(m for m in wire_4 if m["role"] == "assistant")
    wt_4 = [m for m in wire_4 if m["role"] == "tool"]
    assert len(wa_4["tool_calls"]) == 4 and len(wt_4) == 4
    assert [tc["id"] for tc in wa_4["tool_calls"]] == [t["tool_call_id"] for t in wt_4]
    assert sum("UNKNOWN" in t["content"] for t in wt_4) == 3 and sum(t["content"] == "DATA" for t in wt_4) == 1
    resp_4 = _chat_messages_to_responses_input(san_4)
    assert [it["call_id"] for it in resp_4 if it.get("type") == "function_call"] == [
        it["call_id"] for it in resp_4 if it.get("type") == "function_call_output"
    ]
    assert len([it for it in resp_4 if it.get("type") == "function_call"]) == 4

    # R33 P2-3 (Mistral Chat) + R33 P2-4 (call_id-only assistant call without id field).
    for tc, provider in (
        ({"id": "fc_write", "call_id": "call_original", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}, "mistral"),
        ({"id": "same|fc_write", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}, "mistral"),
        ({"call_id": "call_original", "response_item_id": "fc_write", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}, "openai"),
    ):
        msgs_t = [
            {"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
            {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, "tool_calls": [tc]},
            {"role": "tool", "tool_call_id": "fc_write", "content": "DATA", _DB_PERSISTED_MARKER: True},
            {"role": "user", "content": "next"},
        ]
        repair_message_sequence(None, msgs_t, store_read=True)
        built_t, _ = build_api_messages(
            dummy_agent, msgs_t, ext_prefetch_cache={}, plugin_user_context="",
            active_system_prompt="sys", current_turn_user_idx=len(msgs_t) - 1,
        )
        san_t = sanitize_api_messages(built_t)
        wire_t = ChatCompletionsTransport().convert_messages(san_t, provider=provider)
        wa_t = next(m for m in wire_t if m["role"] == "assistant")
        wt_t = [m for m in wire_t if m["role"] == "tool"]
        assert wa_t["tool_calls"][0].get("id") and wa_t["tool_calls"][0]["id"] == wt_t[0]["tool_call_id"]
        assert wt_t[0]["content"] == "DATA"

    # R34 P2-1: overlapping named bridge receipt (create_issue) on [create] + [create, update]
    # is rejected as ambiguous across both call orders, absent and shared UIDs, and all 3 transports;
    # both calls survive with UNKNOWN and exact 1:1 wire IDs.
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS

    tc_a = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}]}'}}
    tc_b = {"id": "same", "type": "function", "function": {"name": "tool_call", "arguments": '{"calls": [{"name": "connectors__github__create_issue", "arguments": {}}, {"name": "connectors__github__update_issue", "arguments": {}}]}'}}
    for shared_uid in (False, True):
        for order in ("ab", "ba"):
            asst_o = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
                      "tool_calls": [tc_a, tc_b] if order == "ab" else [tc_b, tc_a]}
            rcpt_o = {"role": "tool", "tool_call_id": "same", "tool_name": "connectors__github__create_issue",
                      "content": "DATA", _DB_PERSISTED_MARKER: True}
            if shared_uid:
                asst_o[TOOL_CALL_UIDS] = {"same": "u"}
                rcpt_o[TOOL_CALL_UID] = "u"
            msgs_o = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, asst_o, rcpt_o, {"role": "user", "content": "next"}]
            repair_message_sequence(None, msgs_o, store_read=True)
            built_o, _ = build_api_messages(
                dummy_agent, msgs_o, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(msgs_o) - 1,
            )
            san_o = sanitize_api_messages(built_o)
            for prov in ("openai", "mistral"):
                w_o = ChatCompletionsTransport().convert_messages(san_o, provider=prov)
                wa_o = next(m for m in w_o if m["role"] == "assistant")
                wt_o = [m for m in w_o if m["role"] == "tool"]
                assert len(wa_o["tool_calls"]) == 2 and len(wt_o) == 2
                assert [tc["id"] for tc in wa_o["tool_calls"]] == [t["tool_call_id"] for t in wt_o]
                assert all("UNKNOWN" in t["content"] for t in wt_o)
            resp_o = _chat_messages_to_responses_input(san_o)
            rc_o = [it["call_id"] for it in resp_o if it.get("type") == "function_call"]
            ro_o = [it["call_id"] for it in resp_o if it.get("type") == "function_call_output"]
            assert len(rc_o) == 2 and rc_o == ro_o
            assert all("UNKNOWN" in it["output"] for it in resp_o if it.get("type") == "function_call_output")


def test_mixed_uidless_and_uid_folded_writes_preserve_unknown_and_receipt():
    """Verify R35 P2-1: folded legacy UID-less write + UID-bearing write keep UNKNOWN and B's receipt."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER, repair_message_sequence

    dummy_agent = _dummy_agent()
    asst_a = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
              "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}}]}
    asst_b = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u2"},
              "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}}]}
    rcpt_b = {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "u2", "content": "B success", _DB_PERSISTED_MARKER: True}

    for order in ("ab", "ba"):
        for with_rcpt in (False, True):
            assts = [dict(asst_a), dict(asst_b)] if order == "ab" else [dict(asst_b), dict(asst_a)]
            msgs = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, *assts,
                    *([dict(rcpt_b)] if with_rcpt else []), {"role": "user", "content": "next"}]
            for _ in range(2):
                repair_message_sequence(None, msgs, store_read=True)
                built, _ = build_api_messages(
                    dummy_agent, msgs, ext_prefetch_cache={}, plugin_user_context="",
                    active_system_prompt="sys", current_turn_user_idx=len(msgs) - 1,
                )
                san = sanitize_api_messages(built)
                for prov in ("openai", "mistral"):
                    wire = ChatCompletionsTransport().convert_messages(san, provider=prov)
                    wa = next(m for m in wire if m["role"] == "assistant")
                    wt = [m for m in wire if m["role"] == "tool"]
                    assert len(wa["tool_calls"]) == 2 and len(wt) == 2
                    assert [tc["id"] for tc in wa["tool_calls"]] == [t["tool_call_id"] for t in wt]
                    by_path = {tc["function"]["arguments"]: t["content"] for tc, t in zip(wa["tool_calls"], wt)}
                    assert "UNKNOWN" in by_path['{"path":"A"}']
                    assert (by_path['{"path":"B"}'] == "B success") if with_rcpt else ("UNKNOWN" in by_path['{"path":"B"}'])
                resp = _chat_messages_to_responses_input(san)
                rc = [it["call_id"] for it in resp if it.get("type") == "function_call"]
                ro = [it["call_id"] for it in resp if it.get("type") == "function_call_output"]
                assert len(rc) == 2 and rc == ro

    # R36 P2-1: 3-call mixed UID fold [A(write, None), B(write, u2), C(read, None)] preserves A -> UNKNOWN
    # and B -> UNKNOWN / B success across ABC and CBA orderings, repeated repair, and all 3 transports.
    asst_c = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
              "tool_calls": [{"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"C"}'}}]}
    for order in ("abc", "cba"):
        for with_rcpt in (False, True):
            assts_3 = [dict(asst_a), dict(asst_b), dict(asst_c)] if order == "abc" else [dict(asst_c), dict(asst_b), dict(asst_a)]
            msgs_3 = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, *assts_3,
                      *([dict(rcpt_b)] if with_rcpt else []), {"role": "user", "content": "next"}]
            for _ in range(2):
                repair_message_sequence(None, msgs_3, store_read=True)
                built_3, _ = build_api_messages(
                    dummy_agent, msgs_3, ext_prefetch_cache={}, plugin_user_context="",
                    active_system_prompt="sys", current_turn_user_idx=len(msgs_3) - 1,
                )
                san_3 = sanitize_api_messages(built_3)
                for prov in ("openai", "mistral"):
                    w3 = ChatCompletionsTransport().convert_messages(san_3, provider=prov)
                    wa3 = next(m for m in w3 if m["role"] == "assistant")
                    wt3 = [m for m in w3 if m["role"] == "tool"]
                    assert len(wa3["tool_calls"]) == 2 and len(wt3) == 2
                    assert [tc["id"] for tc in wa3["tool_calls"]] == [t["tool_call_id"] for t in wt3]
                    by_p3 = {tc["function"]["arguments"]: t["content"] for tc, t in zip(wa3["tool_calls"], wt3)}
                    assert "UNKNOWN" in by_p3['{"path":"A"}']
                    assert (by_p3['{"path":"B"}'] == "B success") if with_rcpt else ("UNKNOWN" in by_p3['{"path":"B"}'])
                resp_3 = _chat_messages_to_responses_input(san_3)
                assert [it["call_id"] for it in resp_3 if it.get("type") == "function_call"] == [
                    it["call_id"] for it in resp_3 if it.get("type") == "function_call_output"
                ]

    # R36 P2-2: mixed positional [None, "u2"] / ["u2", None] UID maps survive SQLite stamping + JSON codec
    # round-trip without clobbering B's "u2", so reload keeps BOTH A -> UNKNOWN and B -> "B success".
    from persistence.sqlite.conversation._store.identity import _tool_call_uids_json, _uid_map
    from persistence.sqlite.conversation._store.messages import _stamp_tool_call_uids
    from session_rules.recovery import without_projected_orphans

    for order in ("ab", "ba"):
        assts_p = [dict(asst_a), dict(asst_b)] if order == "ab" else [dict(asst_b), dict(asst_a)]
        msgs_p = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, *assts_p, dict(rcpt_b)]
        repair_message_sequence(None, msgs_p, store_read=True)
        durable = [dict(m) for m in without_projected_orphans(msgs_p)]
        batch_index: dict[str, str] = {}
        reloaded: list[dict] = []
        for row in durable:
            _stamp_tool_call_uids(row, row.get("tool_calls"), batch_index)
            if row["role"] == "assistant":
                raw_json = _tool_call_uids_json(row)
                reloaded.append({**row, TOOL_CALL_UIDS: _uid_map(raw_json), _DB_PERSISTED_MARKER: True})
            else:
                reloaded.append({**row, _DB_PERSISTED_MARKER: True})
        reloaded.append({"role": "user", "content": "after reload"})
        repair_message_sequence(None, reloaded, store_read=True)
        asst_r = next(m for m in reloaded if m["role"] == "assistant")
        tools_r = [m for m in reloaded if m["role"] == "tool"]
        assert len(asst_r["tool_calls"]) == 2 and len(tools_r) == 2
        assert any("UNKNOWN" in t["content"] for t in tools_r) and any(t["content"] == "B success" for t in tools_r)


def test_sqlite_stamping_and_restore_fallback_for_mixed_uid_runs():
    """Verify R37/R38 P2-1: named legacy receipts resolve to their own occurrence on both folded and
    unfolded contiguous assistant runs across SQLite stamping, restore fallback, and all 3 transports."""
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from persistence.sqlite.conversation._store.identity import _tool_call_uids_json, _uid_map
    from persistence.sqlite.conversation._store.messages import _stamp_tool_call_uids
    from session_rules.recovery import without_projected_orphans
    from session_rules.turns import (
        TOOL_CALL_UID, TOOL_CALL_UIDS, _DB_PERSISTED_MARKER,
        index_tool_call_uids, repair_message_sequence, resolve_tool_call_uid,
    )

    dummy_agent = _dummy_agent()
    asst_a = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
              "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}}]}
    asst_b = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u2"},
              "tool_calls": [{"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}}]}
    asst_c = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True,
              "tool_calls": [{"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"C"}'}}]}
    asst_d = {"role": "assistant", "content": "", _DB_PERSISTED_MARKER: True, TOOL_CALL_UIDS: {"same": "u2"},
              "tool_calls": [{"id": "same", "type": "function", "function": {"name": "patch", "arguments": '{"path":"D"}'}}]}
    rcpt_b = {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "u2", "content": "B success", _DB_PERSISTED_MARKER: True}
    rcpt_c = {"role": "tool", "tool_call_id": "same", "tool_name": "read_file", "content": "DATA", _DB_PERSISTED_MARKER: True}
    rcpt_d = {"role": "tool", "tool_call_id": "same", "tool_name": "patch", "content": "patch saved", _DB_PERSISTED_MARKER: True}

    msgs_r37 = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True},
                dict(asst_c), dict(asst_b), dict(asst_a), dict(rcpt_c), dict(rcpt_b)]
    repair_message_sequence(None, msgs_r37, store_read=True)
    durable_37 = [dict(m) for m in without_projected_orphans(msgs_r37)]
    bidx_37: dict = {}
    reloaded_37: list[dict] = []
    for row in durable_37:
        _stamp_tool_call_uids(row, row.get("tool_calls"), bidx_37)
        if row["role"] == "assistant":
            reloaded_37.append({**row, TOOL_CALL_UIDS: _uid_map(_tool_call_uids_json(row)), _DB_PERSISTED_MARKER: True})
        else:
            reloaded_37.append({**row, _DB_PERSISTED_MARKER: True})
    reloaded_37.append({"role": "user", "content": "after reload"})
    repair_message_sequence(None, reloaded_37, store_read=True)
    asst_37 = next(m for m in reloaded_37 if m["role"] == "assistant")
    tools_37 = [m for m in reloaded_37 if m["role"] == "tool"]
    assert len(asst_37["tool_calls"]) == 3 and len(tools_37) == 3
    assert {t["content"] for t in tools_37 if "UNKNOWN" not in t["content"]} == {"DATA", "B success"}

    msgs_d = [{"role": "user", "content": "go", _DB_PERSISTED_MARKER: True}, dict(asst_d), dict(asst_a), dict(rcpt_d)]
    repair_message_sequence(None, msgs_d, store_read=True)
    durable_d = [dict(m) for m in without_projected_orphans(msgs_d)]
    bidx_d: dict = {}
    for row in durable_d:
        _stamp_tool_call_uids(row, row.get("tool_calls"), bidx_d)
    assert next(r for r in durable_d if r["role"] == "tool")[TOOL_CALL_UID] == "u2"
    ridx: dict = {}
    index_tool_call_uids(ridx, next(r for r in durable_d if r["role"] == "assistant"))
    assert resolve_tool_call_uid(ridx, "same", tool_name="patch") == "u2"
    assert resolve_tool_call_uid(ridx, "same", tool_name="read_file") is None

    # R38 P2-1: separate consecutive (UNFOLDED) assistant rows resolve identically to folded rows across
    # BOTH SQLite stamping (_stamp_tool_call_uids) and restore-time fallback (extend=True), and all 3 transports.
    for split_rows, expected_real in (
        ([{"role": "user", "content": "go"}, dict(asst_d), dict(asst_a), dict(rcpt_d)], {"patch saved"}),
        ([{"role": "user", "content": "go"}, dict(asst_c), dict(asst_b), dict(asst_a), dict(rcpt_c), dict(rcpt_b)],
         {"DATA", "B success"}),
    ):
        for strip_stored_uid in (False, True):
            batch_rows = [dict(r) for r in split_rows]
            bidx_s: dict = {}
            reloaded_s: list[dict] = []
            for row in batch_rows:
                _stamp_tool_call_uids(row, row.get("tool_calls"), bidx_s)
                if row["role"] == "assistant":
                    reloaded_s.append({**row, TOOL_CALL_UIDS: _uid_map(_tool_call_uids_json(row)), _DB_PERSISTED_MARKER: True})
                else:
                    out_row = {**row, _DB_PERSISTED_MARKER: True}
                    if strip_stored_uid and out_row["role"] == "tool" and out_row.get("tool_name") in ("patch", "read_file"):
                        out_row.pop(TOOL_CALL_UID, None)
                    reloaded_s.append(out_row)
            if strip_stored_uid:
                # Exercise restore-time fallback over contiguous unindexed_tool_owners.
                tidx: dict = {}
                owners = [m for m in reloaded_s if m["role"] == "assistant"]
                for idx_o, owner in enumerate(owners):
                    index_tool_call_uids(tidx, owner, extend=(idx_o > 0))
                for m in reloaded_s:
                    if m["role"] == "tool" and not m.get(TOOL_CALL_UID):
                        if uid_fb := resolve_tool_call_uid(tidx, m["tool_call_id"], tool_name=m.get("tool_name")):
                            m[TOOL_CALL_UID] = uid_fb
            reloaded_s.append({"role": "user", "content": "after split reload"})
            repair_message_sequence(None, reloaded_s, store_read=True)
            built_s, _ = build_api_messages(
                dummy_agent, reloaded_s, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(reloaded_s) - 1,
            )
            san_s = sanitize_api_messages(built_s)
            for prov in ("openai", "mistral"):
                ws = ChatCompletionsTransport().convert_messages(san_s, provider=prov)
                was = next(m for m in ws if m["role"] == "assistant")
                wts = [m for m in ws if m["role"] == "tool"]
                assert len(was["tool_calls"]) == len(expected_real) + 1 == len(wts)
                assert [tc["id"] for tc in was["tool_calls"]] == [t["tool_call_id"] for t in wts]
                assert {t["content"] for t in wts if "UNKNOWN" not in t["content"]} == expected_real
            resp_s = _chat_messages_to_responses_input(san_s)
            assert [it["call_id"] for it in resp_s if it.get("type") == "function_call"] == [
                it["call_id"] for it in resp_s if it.get("type") == "function_call_output"
            ]


def test_unnamed_mixed_tool_uid_inference_and_cross_run_restore_isolation(tmp_path):
    """Verify R39 P2-1 and R39 P2-2 through the production SQLite _rows_to_conversation path."""
    import sqlite3
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.message_metadata import tool_call_uid_from_history
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from persistence.conversation.messages import ConversationRequest, NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS, _merge_consecutive_assistants
    from tests.fixtures.storage_seed import seed_session

    dummy_agent = _dummy_agent()
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        # R39 P2-1: read_file(C, same, no UID) + write_file(B, same, u2) + unnamed tool(same -> DATA, no UID)
        # must NOT stamp u2 onto DATA; write_file(B) retains UNKNOWN across separate & folded, stored & stripped.
        u2 = "2" * 32
        asst_c = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"C"}'}}]}
        asst_b = {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": u2}, "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}}]}
        unnamed_rcpt = {"role": "tool", "tool_call_id": "same", "content": "DATA"}

        # Live cross-flush lookup parity for Reproducer A (separate vs folded).
        asst_d = {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": u2}, "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "patch", "arguments": '{"path":"D"}'}}]}
        asst_a = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"A"}'}}]}
        named_d = {"role": "tool", "tool_call_id": "same", "tool_name": "patch", "content": "patch saved"}
        assert tool_call_uid_from_history([{"role": "user", "content": "go"}, asst_d, asst_a, named_d], 3, {}) == u2
        assert tool_call_uid_from_history([{"role": "user", "content": "go"}, asst_c, asst_b, unnamed_rcpt], 3, {}) is None

        for folded in (False, True):
            for strip_uid in (False, True):
                sid = f"s-r39-p21-{int(folded)}-{int(strip_uid)}"
                seed_session(db, sid, "cli")
                rows = [{"role": "user", "content": "go"}, dict(asst_c), dict(asst_b), dict(unnamed_rcpt)]
                if folded:
                    rows, _ = _merge_consecutive_assistants(rows)
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in rows])
                if strip_uid:
                    with sqlite3.connect(tmp_path / "state.db") as conn:
                        conn.execute("UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool'", (sid,))
                loaded = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
                loaded.append({"role": "user", "content": "next"})
                built, _ = build_api_messages(
                    dummy_agent, loaded, ext_prefetch_cache={}, plugin_user_context="",
                    active_system_prompt="sys", current_turn_user_idx=len(loaded) - 1,
                )
                san = sanitize_api_messages(built)
                for prov in ("openai", "mistral"):
                    wire = ChatCompletionsTransport().convert_messages(san, provider=prov)
                    wa = next(m for m in wire if m["role"] == "assistant")
                    wt = [m for m in wire if m["role"] == "tool"]
                    by_arg = {tc["function"]["arguments"]: t["content"] for tc, t in zip(wa["tool_calls"], wt)}
                    assert "UNKNOWN" in by_arg['{"path":"B"}']
                resp = _chat_messages_to_responses_input(san)
                assert [it["call_id"] for it in resp if it.get("type") == "function_call"] == [
                    it["call_id"] for it in resp if it.get("type") == "function_call_output"
                ]

        # R39 P2-2: cross-run restore isolation when earlier read receipt carries a stored UID vs absent UID.
        ur, uw1, uw2 = "a" * 32, "b" * 32, "c" * 32
        for earlier_has_uid in (False, True):
            sid = f"s-r39-p22-{int(earlier_has_uid)}"
            seed_session(db, sid, "cli")
            seq = [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": ur}, "tool_calls": [
                    {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"R"}'}}]},
                {"role": "tool", "tool_call_id": "same", "tool_name": "read_file", "content": "data",
                 **({TOOL_CALL_UID: ur} if earlier_has_uid else {})},
                {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": uw1}, "tool_calls": [
                    {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"W1"}'}}]},
                {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": uw2}, "tool_calls": [
                    {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"W2"}'}}]},
                {"role": "tool", "tool_call_id": "same", "tool_name": "write_file", "content": "saved"},
            ]
            db.messages.append_batch(sid, [NewMessage.from_live(r) for r in seq])
            with sqlite3.connect(tmp_path / "state.db") as conn:
                if not earlier_has_uid:
                    conn.execute("UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool'", (sid,))
                else:
                    conn.execute(
                        "UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool' AND content = 'saved'",
                        (sid,),
                    )
            loaded2 = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
            write_tools = [m["content"] for m in loaded2 if m["role"] == "tool" and m["content"] != "data"]
            assert len(write_tools) == 2
            assert any("UNKNOWN" in c for c in write_tools) and "saved" in write_tools
    finally:
        db.close()


def test_split_flush_and_cross_round_run_isolation(tmp_path):
    """Verify R40 P2-1 (split-flush & chunked-append) and R40 P2-2 (cross-round run isolation)."""
    import sqlite3
    from agent.agent_runtime_helpers import sanitize_api_messages
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.transports.chat_completions import ChatCompletionsTransport
    from agent.turn_context import build_api_messages
    from persistence.conversation.messages import ConversationRequest, NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS
    from tests.fixtures.storage_seed import seed_session

    dummy_agent = _dummy_agent()
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        u2, ur, uw1, uw2, ux = "2" * 32, "a" * 32, "b" * 32, "c" * 32, "d" * 32
        asst_c = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"C"}'}}]}
        asst_b = {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": u2}, "tool_calls": [
            {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"B"}'}}]}
        unnamed_rcpt = {"role": "tool", "tool_call_id": "same", "content": "DATA"}

        for mode in ("split", "chunk2", "split_chunk1", "split_32_intervening"):
            sid = f"s-r41-p21-{mode}"
            seed_session(db, sid, "cli")
            if mode == "chunk2":
                db.messages.append_batch(
                    sid,
                    [NewMessage.from_live(r) for r in ({"role": "user", "content": "go"}, dict(asst_c), dict(asst_b), dict(unnamed_rcpt))],
                    chunk_rows=2,
                )
            elif mode == "split":
                db.messages.append_batch(sid, [NewMessage.from_live({"role": "user", "content": "go"}), NewMessage.from_live(dict(asst_c))])
                db.messages.append_batch(sid, [NewMessage.from_live(dict(asst_b)), NewMessage.from_live(dict(unnamed_rcpt))])
            elif mode == "split_chunk1":
                db.messages.append_batch(sid, [NewMessage.from_live({"role": "user", "content": "go"}), NewMessage.from_live(dict(asst_c))])
                db.messages.append_batch(sid, [NewMessage.from_live(dict(asst_b)), NewMessage.from_live(dict(unnamed_rcpt))], chunk_rows=1)
            else:
                intervening = [NewMessage.from_live({"role": "assistant", "content": f"note {k}"}) for k in range(32)]
                db.messages.append_batch(sid, [NewMessage.from_live({"role": "user", "content": "go"}), NewMessage.from_live(dict(asst_c)), *intervening])
                db.messages.append_batch(sid, [NewMessage.from_live(dict(asst_b)), NewMessage.from_live(dict(unnamed_rcpt))])
            loaded_40 = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
            loaded_40.append({"role": "user", "content": "next"})
            built_40, _ = build_api_messages(
                dummy_agent, loaded_40, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(loaded_40) - 1,
            )
            san_40 = sanitize_api_messages(built_40)
            for prov in ("openai", "mistral"):
                w40 = ChatCompletionsTransport().convert_messages(san_40, provider=prov)
                wa40 = next(m for m in w40 if m["role"] == "assistant")
                wt40 = [m for m in w40 if m["role"] == "tool"]
                by_a40 = {tc["function"]["arguments"]: t["content"] for tc, t in zip(wa40["tool_calls"], wt40)}
                assert "UNKNOWN" in by_a40['{"path":"B"}']
            resp_40 = _chat_messages_to_responses_input(san_40)
            assert [it["call_id"] for it in resp_40 if it.get("type") == "function_call"] == [
                it["call_id"] for it in resp_40 if it.get("type") == "function_call_output"
            ]

        for head_kind in ("other_call", "text_only"):
            for strip_w_uid in (False, True):
                sid = f"s-r41-p22-{head_kind}-{int(strip_w_uid)}"
                seed_session(db, sid, "cli")
                head_msg = (
                    {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"other": ux}, "tool_calls": [
                        {"id": "other", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"X"}'}}]}
                    if head_kind == "other_call"
                    else {"role": "assistant", "content": "working"}
                )
                seq_x = [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": ur}, "tool_calls": [
                        {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"R"}'}}]},
                    {"role": "tool", "tool_call_id": "same", "tool_name": "read_file", "content": "data", TOOL_CALL_UID: ur},
                    head_msg,
                    {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": uw1}, "tool_calls": [
                        {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"W1"}'}}]},
                    {"role": "assistant", "content": "", TOOL_CALL_UIDS: {"same": uw2}, "tool_calls": [
                        {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"W2"}'}}]},
                    {"role": "tool", "tool_call_id": "same", "tool_name": "write_file", "content": "saved"},
                ]
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in seq_x])
                if strip_w_uid:
                    with sqlite3.connect(tmp_path / "state.db") as conn:
                        conn.execute(
                            "UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool' AND content = 'saved'",
                            (sid,),
                        )
                loaded_x = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
                w_tools_x = [m["content"] for m in loaded_x if m["role"] == "tool" and m["content"] != "data"]
                assert len(w_tools_x) == 2
                assert any("UNKNOWN" in c for c in w_tools_x) and "saved" in w_tools_x
    finally:
        db.close()


def test_composite_alias_shadowing_and_multi_result_chunk_uids(tmp_path):
    """Verify R42 P2-1 (stale composite alias shadowing) and R42 P2-2 (multi-result chunk UIDs)."""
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
        for mode_c in ("single", "split", "restore_fallback"):
            sid = f"s-r42-p21-{mode_c}"
            seed_session(db, sid, "cli")
            r1 = [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "same|fc_x", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"1"}'}}]},
                {"role": "tool", "tool_call_id": "same|fc_x", "content": "first"},
            ]
            r2 = [
                {"role": "assistant", "content": "working"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "same", "response_item_id": "fc_x", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"2"}'}}]},
                {"role": "tool", "tool_call_id": "same|fc_x", "content": "second"},
            ]
            if mode_c == "single":
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in (*r1, *r2)])
            else:
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in r1])
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in r2])
            if mode_c == "restore_fallback":
                with sqlite3.connect(tmp_path / "state.db") as conn:
                    conn.execute(
                        "UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool' AND content = 'second'",
                        (sid,),
                    )
            loaded_c = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
            loaded_c.append({"role": "user", "content": "next"})
            built_c, _ = build_api_messages(
                dummy_agent, loaded_c, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(loaded_c) - 1,
            )
            san_c = sanitize_api_messages(built_c)
            for prov in ("openai", "mistral"):
                wc = ChatCompletionsTransport().convert_messages(san_c, provider=prov)
                t_contents = [m["content"] for m in wc if m["role"] == "tool"]
                assert t_contents == ["first", "second"]
            resp_c = _chat_messages_to_responses_input(san_c)
            assert [it["output"] for it in resp_c if it.get("type") == "function_call_output"] == ["first", "second"]

        # R42 P2-2: multi-result runs split across chunk_rows=1, 2, 4 keep durable SQLite UIDs on EVERY result.
        for chunk_sz in (1, 2, 4):
            sid = f"s-r42-p22-c{chunk_sz}"
            seed_session(db, sid, "cli")
            multi = [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"a"}'}},
                    {"id": "b", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"b"}'}},
                ]},
                {"role": "tool", "tool_call_id": "a", "content": "one"},
                {"role": "tool", "tool_call_id": "b", "content": "two"},
            ]
            db.messages.append_batch(sid, [NewMessage.from_live(r) for r in multi], chunk_rows=chunk_sz)
            with sqlite3.connect(tmp_path / "state.db") as conn:
                uids_stored = [
                    r[0] for r in conn.execute(
                        "SELECT tool_call_uid FROM messages WHERE session_id = ? AND role = 'tool' ORDER BY id ASC", (sid,),
                    ).fetchall()
                ]
            assert len(uids_stored) == 2 and all(isinstance(u, str) and len(u) == 32 for u in uids_stored)
            assert len(set(uids_stored)) == 2
    finally:
        db.close()


def test_shared_secondary_and_stale_atomic_secondary_ownership(tmp_path):
    """Verify R43 P2-1 (shared secondary aliases) and R43 P2-2 (stale atomic secondary across rounds)."""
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
        # R43 P2-1: two same-name calls sharing response_item_id="fc_shared" with distinct primaries.
        for chunk_sz in (None, 1, 2):
            for strip_uid in (False, True):
                sid = f"s-r43-p21-{chunk_sz}-{int(strip_uid)}"
                seed_session(db, sid, "cli")
                rows = [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "call_a", "response_item_id": "fc_shared", "type": "function",
                         "function": {"name": "write_file", "arguments": '{"path":"A"}'}},
                        {"id": "call_b", "response_item_id": "fc_shared", "type": "function",
                         "function": {"name": "write_file", "arguments": '{"path":"B"}'}},
                    ]},
                    {"role": "tool", "tool_call_id": "call_a|fc_shared", "tool_name": "write_file", "content": "saved A"},
                    {"role": "tool", "tool_call_id": "call_b|fc_shared", "tool_name": "write_file", "content": "saved B"},
                ]
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in rows], chunk_rows=chunk_sz)
                if strip_uid:
                    with sqlite3.connect(tmp_path / "state.db") as conn:
                        conn.execute("UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool'", (sid,))
                else:
                    with sqlite3.connect(tmp_path / "state.db") as conn:
                        uids = [r[0] for r in conn.execute(
                            "SELECT tool_call_uid FROM messages WHERE session_id = ? AND role = 'tool' ORDER BY id ASC", (sid,),
                        ).fetchall()]
                    assert len(uids) == 2 and len(set(uids)) == 2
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

        # R43 P2-2: Round 1 write_file(id="same|fc_x") followed by Round 2 legacy write_file(id="same")
        # and result same|fc_x -> "second" across single flush, split flush, and NULL-UID restore fallback.
        for mode in ("single", "split", "single_null", "split_null"):
            sid = f"s-r43-p22-{mode}"
            seed_session(db, sid, "cli")
            r1 = [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "same|fc_x", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"1"}'}}]},
                {"role": "tool", "tool_call_id": "same|fc_x", "content": "first"},
            ]
            r2 = [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "same", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"2"}'}}]},
                {"role": "tool", "tool_call_id": "same|fc_x", "content": "second"},
            ]
            if mode.startswith("single"):
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in (*r1, *r2)])
            else:
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in r1])
                db.messages.append_batch(sid, [NewMessage.from_live(r) for r in r2])
            if mode.endswith("_null"):
                with sqlite3.connect(tmp_path / "state.db") as conn:
                    conn.execute("UPDATE messages SET tool_call_uid = NULL WHERE session_id = ? AND role = 'tool'", (sid,))
            loaded2 = [m.as_openai_message() for m in db.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))]
            loaded2.append({"role": "user", "content": "next"})
            built2, _ = build_api_messages(
                dummy_agent, loaded2, ext_prefetch_cache={}, plugin_user_context="",
                active_system_prompt="sys", current_turn_user_idx=len(loaded2) - 1,
            )
            san2 = sanitize_api_messages(built2)
            for prov in ("openai", "mistral"):
                w2 = ChatCompletionsTransport().convert_messages(san2, provider=prov)
                assert [m["content"] for m in w2 if m["role"] == "tool"] == ["first", "second"]
            resp2 = _chat_messages_to_responses_input(san2)
            assert [it["output"] for it in resp2 if it.get("type") == "function_call_output"] == ["first", "second"]
    finally:
        db.close()
