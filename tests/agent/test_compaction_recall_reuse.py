"""Prepared summaries and persisted user projections must agree on recall (#144449)."""

import pytest

from agent.compaction.modes import prepared as pc
from agent.compaction.context_compressor import ContextCompressor
from agent.memory_context import provider_visible_messages, recalled_sidecar_text, stamp_recall_origin
from agent.turn_context import _stamp_api_content_sidecar, compose_user_api_content, substitute_api_content
from tests.agent.test_prepared_compaction import _grow, _messages, _prepare
from tests.agent.test_prepared_compaction_saved import _close_with_ready_summary, _saved, _stub_summaries
from tests.agent.test_prepared_compaction_would_grow import _agent
from tests.fakes.fake_llm_provider import Text
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _make_compressor(fake_llm):
    return ContextCompressor(
        model="test-model",
        config_context_length=200_000,
        threshold_percent=0.80,
        protect_first_n=2,
        protect_last_n=5,
        summary_target_ratio=0.20,
        quiet_mode=True,
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="sk-fake-test",
        api_mode="chat_completions",
    )


def _recorded_prompts(fake_llm):
    return [
        "\n".join(m.get("content") or "" for m in req["messages"])
        for req in fake_llm.aux_requests()
    ]


@pytest.mark.parametrize("before,after", [("", "NEW_FACT"), ("OLD_FACT", "NEW_FACT"), ("OLD_FACT", ""),
                                          ("OLD_FACT", "OLD_FACT")])
def test_prepared_reuse_tracks_recall_but_not_plugin_text(fake_llm, before, after):
    cc = _make_compressor(fake_llm)
    cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40960, 20000, 2500
    cc.prepared_compaction = pc.PreparedCompaction()
    cc._session_id = "S1"
    msgs = _messages(30)
    row = msgs[5]
    row["message_uid"] = "stable-user"
    if before:
        row["api_content"] = compose_user_api_content(row["content"], before, "PLUGIN_A")
    stamp_recall_origin(row, before)
    fake_llm.push_aux(Text("## Goal\nPrepared."))
    entry = _prepare(cc, msgs)
    assert entry.compress_start <= 5 < entry.compress_end
    row["api_content"] = compose_user_api_content(row["content"], after, "PLUGIN_B")
    stamp_recall_origin(row, after)
    if before != after:
        fake_llm.push_aux(Text("## Goal\nRecomputed."))
    cc.compress(msgs, current_tokens=21000)
    prompts = _recorded_prompts(fake_llm)
    assert len(prompts) == (2 if before != after else 1)
    assert ("OLD_FACT" in prompts[0]) == bool(before)
    assert ("NEW_FACT" in prompts[-1]) == (after == "NEW_FACT")
    assert ("OLD_FACT" in prompts[-1]) == (after == "OLD_FACT")
    assert all("PLUGIN_" not in prompt for prompt in prompts)


def test_restore_discards_pre_recall_version_even_with_matching_identities(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "S-SAVED", "test")
    msgs = _messages(30)[1:]
    msgs[6]["api_content"] = compose_user_api_content(msgs[6]["content"], "appointment", "")
    stamp_recall_origin(msgs[6], "appointment")
    _close_with_ready_summary(db, msgs).close()
    db.sessions.patch_model_config("S-SAVED", {pc.SAVED_SUMMARY_KEY: {**_saved(db), "version": 1}})
    second, calls = _agent(db, "S-SAVED"), []
    _stub_summaries(second, calls)
    second._compress_context(_grow(msgs, 6), "sys", approx_tokens=21000, task_id="S-SAVED")
    assert calls == [False]
    assert _saved(db) is None


@pytest.mark.parametrize("write", ["fresh", "early", "in_place"])
@pytest.mark.parametrize("surface", ["desktop", "cli"])
def test_projected_recall_survives_reload_without_exposing_wire_notes(tmp_path, fake_llm, surface, write):
    from gateway.run_turn_runner import _reply_context_model_message
    from hermes_cli.cli_render import _prepend_note_to_message

    db = storage_handle(tmp_path)
    seed_session(db, "quoted", "test")
    agent = _agent(db, "quoted")
    agent._session_db_created = True
    clean = "And when exactly?"
    if surface == "desktop":
        live, clean = _reply_context_model_message(clean, {"row_id": 3, "author": "assistant", "excerpt": "PRIVATE_NOTE"})
    else:
        live = _prepend_note_to_message(clean, "PRIVATE_NOTE")
    agent._persist_user_message_idx, agent._persist_user_message_override = 0, clean
    messages = [{"role": "user", "content": live, "display_metadata": {"keep": "yes"}}]
    if write != "fresh":
        agent._flush_messages_to_session_db(messages, None)
    if write == "in_place":
        messages[0].pop("_row_id")
        agent._last_compaction_in_place = True
    _stamp_api_content_sidecar(agent, messages, 0, "Quartz 14:37 CET", "PLUGIN_ONLY",
                               preflight_compressed=write == "in_place")
    agent._flush_messages_to_session_db(messages, None)
    (stored,) = conversation(db, "quoted")
    assert stored["content"] == clean and stored["display_metadata"]["keep"] == "yes"
    assert provider_visible_messages([stored])[0]["display_metadata"] == {"keep": "yes"}
    assert not recalled_sidecar_text({**stored, "display_metadata": {}})
    assert not recalled_sidecar_text({**stored, "content": "Edited"})
    assert not recalled_sidecar_text({**stored, "message_uid": "other"})
    assert not recalled_sidecar_text({**stored, "api_content": stored["api_content"].replace("Quartz", "Forged")})
    replay = stored.copy()
    substitute_api_content(replay)
    assert replay["content"] == compose_user_api_content(live, "Quartz 14:37 CET", "PLUGIN_ONLY")
    fake_llm.push_aux(Text("## Goal\nContinue."))
    _make_compressor(fake_llm)._generate_summary([stored, {"role": "assistant", "content": "OK"}])
    (prompt,) = _recorded_prompts(fake_llm)
    assert "Quartz 14:37 CET" in prompt.partition("MEMORY PROVIDER CONTEXT:")[2]
    assert clean in prompt and "PRIVATE_NOTE" not in prompt and "PLUGIN_ONLY" not in prompt


def test_summary_recovers_only_fenced_prefetch_as_provider_evidence(fake_llm):
    fact = "Quartz orchard appointment at 14:37 CET"
    secret = "sk-" + "b" * 30
    sidecar = compose_user_api_content("Schedule?", f"{fact}\napi key: {secret}", "PLUGIN_OFFER")
    turns = [
        {"role": "user", "content": "Schedule?", "api_content": sidecar},
        {"role": "assistant", "content": "Which detail?"},
        {"role": "user", "content": "And when exactly?"},
    ]
    stamp_recall_origin(turns[0], f"{fact}\napi key: {secret}")
    original = turns[0].copy()
    fake_llm.push_aux(Text("## Goal\nConfirm the time."))
    _make_compressor(fake_llm)._generate_summary(turns)

    (prompt,) = _recorded_prompts(fake_llm)
    transcript, _, evidence = prompt.partition("MEMORY PROVIDER CONTEXT:")
    assert fact in evidence and fact not in transcript
    assert "PLUGIN_OFFER" not in prompt and secret not in prompt
    assert turns[0] == original


def test_summary_recall_is_bounded_and_yields_to_explicit_provider_context(fake_llm):
    def row(note):
        msg = {"role": "user", "content": "Check", "api_content": compose_user_api_content("Check", note, "")}
        stamp_recall_origin(msg, note)
        return msg

    turns = [
        row("Oldest note"), row("x" * 6100), row("Latest note"), row("Latest note"),
        {**row("Wrong prefix"), "content": "Edited"},
        {**row("Wrong role"), "role": "assistant"},
        {**row("Hidden note"), "display_kind": "hidden"},
        {"role": "user", "content": "Check", "api_content": "Check\n\n<memory-context>Unframed</memory-context>"},
    ]
    for context in ("", "Fresh provider checkpoint"):
        fake_llm.push_aux(Text("## Goal\nContinue."))
        _make_compressor(fake_llm)._generate_summary(turns, memory_context=context)

    fallback, explicit = _recorded_prompts(fake_llm)
    assert fallback.count("Latest note") == 1 and "Oldest note" not in fallback
    for excluded in ("Wrong prefix", "Wrong role", "Hidden note", "Unframed", "x" * 6100):
        assert excluded not in fallback
    assert "Fresh provider checkpoint" in explicit and "Latest note" not in explicit
