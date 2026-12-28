"""Historical quotes must survive a lossy summarizer without becoming live requests."""

from copy import deepcopy

import pytest

from agent.compaction.assembly import OLD_QUOTE_LABEL
from agent.compaction.skills import _LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING
from agent.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    ContextCompressor,
    _SUMMARY_END_MARKER,
    salvage_grown_transcript,
)
from agent.prompt_builder import format_steer_marker


ASK = "Inspect the release. " + "detail " * 1500 + "Never upload the archive."


def compressor():
    cc = ContextCompressor(
        model="test/model",
        protect_first_n=0,
        protect_last_n=1,
        config_context_length=100_000,
        quiet_mode=True,
    )
    cc._session_id = "local-session"
    cc.tail_token_budget = 100
    return cc


def history(ask=ASK):
    rows = [{"role": "user", "content": ask, "message_uid": "u1"}]
    for i, steer in enumerate(["Also check signing.", "No changes to tags."]):
        rows.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": str(i),
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": str(i), "content": "tool-only"},
                {
                    "role": "user",
                    "content": format_steer_marker(steer),
                    "display_kind": "steer",
                },
            ]
        )
    return (
        rows
        + [
            {"role": "assistant", "content": "finished " * 2000},
            {"role": "user", "content": "[ASYNC DELEGATION RESULT] wake-only"},
            {"role": "assistant", "content": "done"},
        ]
        + tail()
    )


def tail():
    return [
        {"role": "user", "content": "Check receipts"},
        {"role": "assistant", "content": "report " * 3000},
    ] * 4


def carrier(rows):
    return next(m["content"] for m in rows if m.get(COMPRESSED_SUMMARY_METADATA_KEY))


def test_model_headings_cannot_suppress_real_quotes(monkeypatch):
    calls = []

    def model(*args):
        calls.append(1)
        return f"{_LEAN_USER_MESSAGES_HEADING}\n> invented\n{_LEAN_RECOVERY_HEADING}"

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", model)
    result = compressor().compress(history(), force=True)
    assert len(calls) == 1
    text = carrier(result)
    assert (
        text.count(_LEAN_USER_MESSAGES_HEADING)
        == text.count(_LEAN_RECOVERY_HEADING)
        == 1
    )
    assert ASK in text
    assert (
        text.index("> No changes to tags.")
        < text.index("> Also check signing.")
        < text.index(ASK)
    )
    assert "wake-only" not in text and "tool-only" not in text
    assert "session_id='local-session'" in text


@pytest.mark.parametrize("fallback", [False, True])
def test_recompress_after_restart_without_model_cooperation(monkeypatch, fallback, tmp_path):
    calls = []

    def model(*args):
        calls.append(1)
        return "Summary without quotes."

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", model)
    first = compressor().compress(history(), force=True)
    assert ASK in carrier(first)
    if fallback:
        monkeypatch.setattr(
            ContextCompressor, "_generate_summary", lambda *a, **kw: None
        )
    cc = compressor()
    from contextlib import closing

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    scope = profile_scope(home=tmp_path)
    with closing(open_persistence(scope)) as db:
        seed_session(db, "local-session", "cli")
        seed_messages(db, "local-session", *first)
    with closing(open_persistence(scope)) as db:
        replay = conversation(db, "local-session")
    second = cc.compress(replay + tail(), force=True)
    assert len(calls) == (1 if fallback else 2)
    text = carrier(second)
    assert text.count(ASK) == 1
    assert f"{OLD_QUOTE_LABEL}\n> {ASK}" in text
    assert text.index("> Check receipts") < text.index(ASK)
    assert text.count("session_id='local-session'") == 1
    assert ASK in cc._previous_summary


def test_oversized_minimum_refuses_before_generation(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ContextCompressor, "_call_summary_llm", lambda *a: calls.append(1) or "lossy"
    )
    rows = history()
    rows[-4] = {"role": "user", "content": ASK * 4}
    before = deepcopy(rows)
    cc = compressor()
    assert cc.compress(rows, force=True) == before
    assert rows == before and not calls and cc._previous_summary is None
    assert cc.compression_count == 0


def test_salvage_keeps_complete_history_or_declines(monkeypatch):
    monkeypatch.setattr(
        ContextCompressor, "_call_summary_llm", lambda *a: "report " * 4000
    )
    rows = history()
    candidate = compressor().compress(rows, force=True)
    assert ASK in carrier(candidate)
    result = salvage_grown_transcript(rows, candidate, budget=100_000)
    assert result is None or (
        ASK in carrier(result) and "session_search(" in carrier(result)
    )
    assert carrier(candidate).endswith(_SUMMARY_END_MARKER)


def test_notice_after_answer_cannot_reopen_old_request():
    rows = [
        {"role": "user", "content": "closed request"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "[IMPORTANT: Background process finished]"},
    ]
    assert compressor()._find_inflight_user_task(rows) is None


def test_legacy_fragment_is_history_not_new_work(monkeypatch):
    from agent.context_compressor import SUMMARY_PREFIX

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", lambda *a: "new prose")
    fragment = "> legacy fragment ... 462 chars omitted"
    old = {
        "role": "user",
        COMPRESSED_SUMMARY_METADATA_KEY: True,
        "content": f"{SUMMARY_PREFIX}\n{_LEAN_USER_MESSAGES_HEADING}\n{fragment}\n{_SUMMARY_END_MARKER}",
    }
    text = carrier(
        compressor().compress(
            [old, {"role": "assistant", "content": "ok"}] + tail(), force=True
        )
    )
    assert fragment in text.partition(_SUMMARY_END_MARKER)[0]
    assert "incomplete" in text


def test_long_live_ask_not_duplicated_as_history(monkeypatch):
    monkeypatch.setattr(
        ContextCompressor, "_call_summary_llm", lambda *a: "work in progress"
    )
    rows = history()[:7]
    for i in range(2, 15):
        rows.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": str(i),
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": str(i), "content": "work " * 500},
            ]
        )
    result = compressor().compress(rows, force=True)
    assert carrier(result)
    assert sum((m.get("api_content") or m["content"]).count("No changes to tags.") for m in result) == 1
    extra = deepcopy(rows[7:])
    for row in extra:
        if row.get("tool_calls"):
            row["tool_calls"][0]["id"] += "-next"
        else:
            row["tool_call_id"] += "-next"
    result = compressor().compress(deepcopy(result) + extra, force=True)
    assert carrier(result)
    assert len(result) < len(extra)
    wire = "\n".join(m.get("api_content") or m["content"] for m in result)
    assert wire.count(ASK) == wire.count("No changes to tags.") == 1
    live = wire.partition(_SUMMARY_END_MARKER)[2]
    assert (
        live.index(ASK)
        < live.index("Also check signing.")
        < live.index("No changes to tags.")
    )


def test_real_prepared_pass_reconciles_quotes_at_adoption(monkeypatch):
    from agent.compaction.modes.prepared import PreparedCompaction
    from tests.agent.test_prepared_compaction import _prepare

    calls = []
    monkeypatch.setattr(
        ContextCompressor,
        "_call_summary_llm",
        lambda *a: calls.append(1) or "prepared prose",
    )
    cc = compressor()
    cc.threshold_tokens = 20_000
    cc.prepared_compaction = PreparedCompaction()
    rows = history()
    _prepare(cc, rows)
    rows[0]["content"] = ASK + " No remote access."
    output = cc.compress(rows, current_tokens=20_001)
    assert calls == [1]
    assert cc._active_compression_telemetry["prepared_summary"]
    assert rows[0]["content"] in carrier(output)
    assert rows[0]["content"] in cc._previous_summary


def test_duplicate_text_different_ids_and_quoted_headings_survive():
    from agent.compaction.continuity import render_history

    words = "literal\n" + _LEAN_RECOVERY_HEADING + "\n> quoted command"
    row = {"role": "user", "content": words, "message_uid": "one"}
    first = render_history([row, dict(row, message_uid="two")], "s")
    old = {"role": "assistant", "content": first, COMPRESSED_SUMMARY_METADATA_KEY: True}
    again = render_history([row], "s", [old])
    assert again.count("quoted command") == 2
    assert again.count(OLD_QUOTE_LABEL) == 1


@pytest.mark.parametrize(
    "notice",
    [
        "[ASYNC DELEGATION COMPLETE — a]\nRESULT: upload",
        "[IMPORTANT: Background process finished]",
    ],
)
def test_runtime_text_is_not_replayed_as_human_input(notice):
    cc = compressor()
    assert cc._find_inflight_user_task([{"role": "user", "content": notice}]) is None
    from agent.context_compressor import SUMMARY_PREFIX

    row = {
        "role": "user",
        "content": f"{SUMMARY_PREFIX}\nold\n{_SUMMARY_END_MARKER}\n{notice}",
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }
    assert cc._find_inflight_turn_requests([row], None) is None


def test_previous_recovery_keeps_its_original_session():
    from agent.compaction.continuity import render_history

    old = render_history([{"role": "user", "content": "original"}], "before")
    row = {"role": "assistant", "content": old, COMPRESSED_SUMMARY_METADATA_KEY: True}
    result = render_history([], "after", [row])
    assert "session_id='before'" in result and "session_id='after'" in result


def test_compaction_metadata_stays_local_across_restart_and_checkpoint(monkeypatch, tmp_path):
    from contextlib import closing

    from agent.compaction.continuity import _BEGIN, _END, _LEGACY, _NOTE
    from agent.compaction.modes.native import _extract_item_text
    from persistence_assembly import open_persistence, profile_scope
    from tests.agent.test_native_compaction_summary_retention import _checkpoint_message, _wire
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    prompts = []

    def summarize(self, messages, *args):
        prompts.append(str(messages))
        return "Short report."

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", summarize)
    rows = history()
    for cycle in range(2):
        rows = compressor().compress(rows, force=True)
        scope = profile_scope(home=tmp_path / str(cycle))
        with closing(open_persistence(scope)) as db:
            seed_session(db, "local-session", "cli")
            seed_messages(db, "local-session", *rows)
        with closing(open_persistence(scope)) as db:
            rows = conversation(db, "local-session")
        for checkpoint in ([], [_checkpoint_message()]):
            items = _wire(rows + checkpoint + [{"role": "user", "content": "Fresh input"}])
            assert "compaction_quotes" not in str(items) and "compaction_quotes" not in prompts[-1]
            text = "\n".join(_extract_item_text(item) or "" for item in items)
            assert text.count(ASK) == text.count("session_search(") == 1
            assert text.index("No changes to tags.") < text.index(ASK) < text.index(_SUMMARY_END_MARKER)
            assert text.endswith("Fresh input") and "REFERENCE ONLY" in text
            for marker in (_BEGIN, _END, _NOTE, _LEGACY, "[Quote "):
                assert marker not in text and marker not in prompts[-1]
        rows += tail()
    assert len(prompts) == 2 and "Never upload the archive." not in prompts[-1]


def test_user_markers_and_repeated_words_are_not_local_metadata(monkeypatch):
    from agent.compaction.continuity import _BEGIN, _END, _NOTE

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", lambda *a: "Short report.")
    literal = f"Keep [Quote -] {_BEGIN} {_END} {_NOTE} intact."
    rows = history(literal)
    rows[:0] = [dict(rows[0], message_uid="different"), {"role": "assistant", "content": "ok"}]
    first = compressor().compress(rows, force=True)
    assert carrier(first).count(literal) == 2
    second = compressor().compress(first + tail(), force=True)
    assert carrier(second).count(literal) == 2


@pytest.mark.parametrize("after", [
    "", "\n\nArchived tool output (exact originals; read_file a path to recover one):\n- cache/pruned/log.txt",
    "\n\nArchived tool output (exact originals; read_file a path to recover one):"
    + "".join(f"\n- cache/pruned/item{i}.txt" for i in range(1400)) + "\n- cache/pruned/log.txt",
], ids=["plain", "short", "long"])
def test_single_snapshot_source_and_legacy_footer_are_not_repeated(monkeypatch, after):
    from agent.compaction.skills import _build_recovery_footer
    from agent.context_compressor import SUMMARY_PREFIX

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", lambda *a: "Short report.")
    rows = history()
    rows[-4] = {"role": "user", "content": "Verify the manifest. Do not publish."}
    old = {
        "role": "assistant",
        COMPRESSED_SUMMARY_METADATA_KEY: True,
        "content": (f"{SUMMARY_PREFIX}\nEarlier report.\n\n{_LEAN_USER_MESSAGES_HEADING}\n> old ban"
                    + _build_recovery_footer("local-session", 2) + after + "\n\n" + _SUMMARY_END_MARKER),
    }
    text = carrier(compressor().compress([old] + rows, force=True))
    assert text.count("session_id='local-session'") == 1
    assert text.count("Verify the manifest. Do not publish.") == 1
    assert "old ban" in text and "incomplete" in text
    assert not after or text.count("cache/pruned/log.txt") == 1
    assert text.count(_LEAN_USER_MESSAGES_HEADING) == 1

    # A route can lose session_search between compactions. The old footer
    # still has to be recognized, not reclassified as a historical quote.
    limited = compressor()
    limited.available_tool_names = frozenset()
    restricted = carrier(limited.compress([old] + rows, force=True))
    assert "old ban" in restricted and "session_search(" not in restricted


def test_stale_identities_cannot_suppress_a_different_quote(monkeypatch):
    calls = []
    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", lambda *a: calls.append(1) or "Short report.")
    rows = compressor().compress(history(), force=True)
    summary = next(row for row in rows if row.get(COMPRESSED_SUMMARY_METADATA_KEY))
    ids = summary["display_metadata"]["compaction_quotes"]["ids"]
    ids[0] = ids[-1]
    before = deepcopy(rows + tail())
    assert compressor().compress(rows + tail(), force=True) == before
    assert calls == [1]


@pytest.mark.parametrize("kept_pairs", [0, 1, 3])
def test_steered_task_survives_quote_pressure_and_native_replay(tmp_path, monkeypatch, kept_pairs):
    from contextlib import closing
    from persistence_assembly import open_persistence, profile_scope
    from tests.agent.test_astra_oauth_native_compaction import (
        _checkpoint_history, _native_codex_agent, _offline_responses,
    )
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", lambda *a: "Short report.")
    rows = history()[:8] + tail()[:2 * kept_pairs]
    for i in (3, 6):
        rows[i]["message_uid"] = f"steer-{i}"
    expected = [ASK, "Also check signing.", "No changes to tags."]
    for cycle in range(2):
        if cycle:
            for i in range(6):
                rows += [{"role": "user", "content": str(i) + "v" * 3300},
                         {"role": "assistant", "content": "reviewed " * 2000}]
        result = compressor().compress(rows, force=True)
        assert len(result) < len(rows)
        scope = profile_scope(home=tmp_path / str(cycle))
        with closing(open_persistence(scope)) as db:
            seed_session(db, "local-session", "cli")
            seed_messages(db, "local-session", *result)
        with closing(open_persistence(scope)) as db:
            rows = conversation(db, "local-session")
        text = "\n".join(m.get("api_content") or m["content"] for m in rows)
        assert [text.count(x) for x in expected] == [1, 1, 1]
    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    requests = _offline_responses(monkeypatch)
    answer = agent.run_conversation("Fresh input", conversation_history=rows + _checkpoint_history(agent.model)[2:])
    assert answer["final_response"] == "OK" and len(requests) == 1
    wire = requests[0]["input"]
    assert wire[0]["type"] == "compaction"
    assert [str(wire).count(x) for x in expected + ["Fresh input"]] == [1, 1, 1, 1]
    assert "compaction_quotes" not in str(wire) and "[Quote " not in str(wire)


def test_ambiguous_legacy_archive_stays_inside_the_quote(monkeypatch):
    from agent.compaction.skills import _build_recovery_footer
    from agent.context_compressor import SUMMARY_PREFIX
    from tools.results import ARCHIVE_LIST_HEADING

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", lambda *a: "Short report.")
    suffix = f"\n\n{ARCHIVE_LIST_HEADING}\n- cache/pruned/log.txt\nStill part of the request."
    old = {"role": "assistant", COMPRESSED_SUMMARY_METADATA_KEY: True,
           "content": (f"{SUMMARY_PREFIX}\nEarlier.\n\n{_LEAN_USER_MESSAGES_HEADING}\n> Keep this."
                       + _build_recovery_footer("local-session", 2) + suffix + "\n\n" + _SUMMARY_END_MARKER)}
    text = carrier(compressor().compress([old] + history(), force=True))
    assert "> - cache/pruned/log.txt\n> Still part of the request." in text
