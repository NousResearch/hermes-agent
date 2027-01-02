"""Unit tests for manual /compress native compaction via Responses compaction_trigger."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.conversation_compression import (
    CompressionCommitFence,
    _run_summary_dispatch,
    _working_attempt_is_current,
    compress_context,
)
from agent.compaction.modes.native import (
    try_native_manual_compaction,
    wrap_compress_with_native_manual,
)
from agent.transports.codex import ResponsesApiTransport


def _make_agent(
    *,
    model: str = "gpt-6.3-astra",
    provider: str = "openai-codex",
    base_url: str = "https://chatgpt.com/backend-api/codex",
    api_mode: str = "codex_responses",
    native_mode: Any = "auto",
    compression_enabled: bool = True,
    checkpoint_required: bool = False,
    replay_enabled: bool = True,
    compressor: Any = None,
    responses_create: Any = None,
) -> SimpleNamespace:
    if compressor is None:
        compressor = ContextCompressor(
            model=model,
            provider=provider,
            base_url=base_url,
            api_mode=api_mode,
            quiet_mode=True,
        )
    client = SimpleNamespace(
        responses=SimpleNamespace(create=responses_create or (lambda **kw: SimpleNamespace(output=[]))),
    )
    return SimpleNamespace(
        model=model,
        provider=provider,
        base_url=base_url,
        api_mode=api_mode,
        codex_responses_native_compaction=native_mode,
        _native_compaction_rejected=False,
        codex_responses_compact_threshold=None,
        runtime_capabilities=None,
        capabilities={},
        _prompt_cache_scope=None,
        _prepare_messages_for_non_vision_model=lambda api_messages: api_messages,
        compression_enabled=compression_enabled,
        compression_checkpoint_required=checkpoint_required,
        compression_in_place=True,
        # Always set on a real AIAgent (agent_init) or declared on it by CompactionHostDefaults.
        _compression_lock_refresh_interval=None, _hard_interrupt_requested=None, _persist_disabled=False,
        _persist_user_message_idx=None, _active_session_turn_lease_holder=None, _compaction_prompt_drift_logged=False,
        _last_compression_lock_error_sid=None, _last_compression_lock_warning_sid=None,
        _last_compression_summary_warning=None, _last_aux_fallback_warning_key=None,
        _last_memory_context_unsupported_engine=None, _compression_skipped_due_to_lock=None,
        _compression_blocked_transient=None, _compression_activity_heartbeat_interval=60.0,
        _active_compression_lock_holder=None,
        context_compressor=compressor,
        client=client,
        tools=None,
        session_id="sess-native-manual-1",
        _cached_system_prompt="You are a helpful coding assistant.",
        _codex_reasoning_replay_enabled=replay_enabled,
        _get_transport=lambda: ResponsesApiTransport(),
        _resolved_api_call_timeout=lambda: 60.0,
        _emit_warning=lambda *_a, **_kw: None,
        _emit_status=lambda *_a, **_kw: None,
        _session_db=None,
        _todo_store=SimpleNamespace(format_for_injection=lambda: "", has_items=lambda: False),
        _memory_manager=None,
        _compression_feasibility_checked=True,
        _compression_feasibility_route=None, _last_compression_timed_out=None,
        _retain_seeded_system_prompt=True,
        _invalidate_system_prompt=lambda: None,
        _build_system_prompt=lambda **_kw: "System prompt",
        _clear_preflight_cache=lambda: None,
        _notify_context_engine_compression=lambda *_a, **_kw: None,
        _is_using_custom_context_engine=False,
        ephemeral_system_prompt=None,
        _prompt_builder_snapshot=None,
        flush_memory_session=lambda *_a, **_kw: None,
        _db_message_count=0,
        _last_flushed_message_count=0,
    )


def _sample_messages() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Remember canary code DELTA-42 and inspect hermes_state.py."},
        {"role": "assistant", "content": "Inspecting hermes_state.py now."},
        {"role": "user", "content": "Check WAL checkpoints too — canary SECOND-ASK-99."},
        {"role": "assistant", "content": "Checked WAL checkpoints."},
    ]


@pytest.mark.parametrize("force", [True, False], ids=["manual", "automatic"])
def test_native_compaction_preserves_plaintext_and_replays_checkpoint(force):
    captured: list[dict[str, Any]] = []

    def fake_create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="compaction",
                    id="cmp_test_1",
                    encrypted_content="enc_blob_payload_123",
                ),
            ],
        )

    agent = _make_agent(responses_create=fake_create)
    msgs = _sample_messages()

    compacted = try_native_manual_compaction(
        agent, msgs, system_message="System prompt", force=force, focus_topic=None,
    )

    assert compacted is not None
    # Full plaintext history is preserved locally (matching automatic native compaction).
    assert len(compacted) == len(msgs)
    assert [m["content"] for m in compacted] == [m["content"] for m in msgs]
    items = compacted[-1]["codex_reasoning_items"]
    assert len(items) == 1
    assert items[0]["type"] == "compaction"
    assert items[0]["encrypted_content"] == "enc_blob_payload_123"
    assert items[0]["_issuer_kind"] == "codex_backend"
    assert items[0]["_issuer_model"] == "gpt-6.3-astra"
    assert agent.context_compressor._last_compression_made_progress is True
    assert agent.context_compressor.awaiting_real_usage_after_compression is True

    assert len(captured) == 1
    sent = captured[0]
    assert "context_management" not in sent
    assert sent["stream"] is True
    assert sent["reasoning"]["effort"] == "low"
    sent_input = sent.get("input") or (sent.get("extra_body") or {}).get("input")
    assert isinstance(sent_input, list) and sent_input[-1] == {"type": "compaction_trigger"}

    # Same model on Codex OAuth: wire shrinks via prune_pre_checkpoint_items and replays checkpoint.
    same_model_kwargs = ResponsesApiTransport().build_kwargs(
        model="gpt-6.3-astra",
        messages=[
            {"role": "system", "content": "System prompt"},
            *compacted,
            {"role": "user", "content": "What was the canary code?"},
        ],
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        is_codex_backend=True,
        context_management=[{"type": "compaction", "compact_threshold": 200_000}],
    )
    replayed_types = [item.get("type") for item in same_model_kwargs["input"] if isinstance(item, dict)]
    assert "compaction" in replayed_types

    # Different model switch: checkpoint is skipped, but ALL earlier user asks remain intact!
    other_model_kwargs = ResponsesApiTransport().build_kwargs(
        model="gpt-6.1-sol",
        messages=[
            {"role": "system", "content": "System prompt"},
            *compacted,
            {"role": "user", "content": "Continue from where we left off."},
        ],
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        is_codex_backend=True,
        context_management=[{"type": "compaction", "compact_threshold": 200_000}],
    )
    rendered = str(other_model_kwargs["input"])
    assert "DELTA-42" in rendered
    assert "SECOND-ASK-99" in rendered
    assert all(
        not (isinstance(item, dict) and item.get("type") == "compaction")
        for item in other_model_kwargs["input"]
    )


def test_local_compress_followed_by_native_compress_commits_through_compress_context():
    """A prior local /compress <focus> followed by a plain native /compress on the same agent must
    advance the working attempt generation and commit cleanly."""
    def fake_create(**_kwargs):
        return SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="compaction",
                    id="cmp_after_local",
                    encrypted_content="enc_blob_after_local_456",
                ),
            ],
        )

    agent = _make_agent(responses_create=fake_create)
    msgs = _sample_messages()

    def fake_local_compress(m, **_kw):
        agent.context_compressor._last_compression_made_progress = True
        agent.context_compressor._last_compress_aborted = False
        agent.context_compressor._last_summary_fallback_used = False
        agent.context_compressor._last_feasibility_skip = False
        return [
            {"role": "user", "content": "Focused summary of DELTA-42 and SECOND-ASK-99."},
            {"role": "assistant", "content": "Ready to continue with focused context."},
        ]

    agent.context_compressor.compress = fake_local_compress

    # Round 1: guided local /compress <focus> (sets _compression_working_attempt_generation)
    after_local, _ = compress_context(
        agent, msgs, "System prompt", force=True, focus_topic="focus on WAL",
    )
    assert len(after_local) == 2
    first_gen = getattr(agent.context_compressor, "_compression_working_attempt_generation", None)
    assert first_gen is not None

    # Round 2: plain native /compress on the SAME agent must advance generation and commit
    after_native, _ = compress_context(
        agent, after_local, "System prompt", force=True, focus_topic=None,
    )
    second_gen = getattr(agent.context_compressor, "_compression_working_attempt_generation", None)
    assert second_gen is not None and second_gen != first_gen
    assert _working_attempt_is_current(agent.context_compressor, second_gen)
    items = after_native[-1].get("codex_reasoning_items") or []
    assert any(i.get("type") == "compaction" and i.get("encrypted_content") == "enc_blob_after_local_456" for i in items)


@pytest.mark.parametrize("must_shorten", [
    {"bypass_cooldown": True, "trigger": "overflow"}, {"trigger": "gateway_hygiene"}], ids=["overflow", "row_limit"])
def test_callers_that_count_rows_get_a_summary_not_a_checkpoint(must_shorten):
    """Overflow recovery and the gateway's message limit judge the stored rows. A checkpoint keeps them all:
    the first would end the turn as "no progress", the second would compact again before every reply."""
    asked = []

    def fake_create(**kwargs):
        asked.append(kwargs)
        return SimpleNamespace(status="completed", output=[
            SimpleNamespace(type="compaction", id="cmp_1", encrypted_content="enc_blob")])

    agent = _make_agent(responses_create=fake_create)
    agent.context_compressor.compress = lambda m, **_kw: [{"role": "user", "content": "Short summary."}]
    automatic, _ = compress_context(agent, _sample_messages(), "System prompt", trigger="post_tool")
    assert len(asked) == 1 and len(automatic) == len(_sample_messages())

    shortened, _ = compress_context(agent, _sample_messages(), "System prompt", **must_shorten)
    assert len(asked) == 1 and len(shortened) < len(_sample_messages())


def test_checkpoint_request_sends_the_instructions_of_a_normal_turn():
    """Other instructions mean another cache key (the whole chat is read again uncached) and, for a
    subagent, a checkpoint written without its task."""
    from agent.turn_context import effective_system_prompt

    asked = []

    def fake_create(**kwargs):
        asked.append(kwargs)
        return SimpleNamespace(status="completed", output=[
            SimpleNamespace(type="compaction", id="cmp_1", encrypted_content="enc_blob")])

    agent = _make_agent(responses_create=fake_create)
    agent.ephemeral_system_prompt = "You are in a Telegram chat."
    assert try_native_manual_compaction(
        agent, _sample_messages(), system_message="Caller fragment", force=False, focus_topic=None) is not None
    sent = {**asked[0], **(asked[0].get("extra_body") or {})}
    assert sent["input"][0]["role"] == "developer"
    assert sent["input"][0]["content"][0]["text"] == effective_system_prompt(agent, agent._cached_system_prompt)


@pytest.mark.parametrize(
    ("kwargs", "agent_overrides"),
    [
        # Automatic compaction off the Codex subscription is the server's own (compact_threshold).
        ({"force": False, "focus_topic": None}, {"provider": "openai", "base_url": "https://api.openai.com/v1"}),
        ({"force": True, "focus_topic": "focus on SQLite"}, {}),
        ({"force": True, "focus_topic": None}, {"native_mode": False}),
        ({"force": True, "focus_topic": None}, {"checkpoint_required": True}),
        ({"force": True, "focus_topic": None}, {"replay_enabled": False}),
        ({"force": True, "focus_topic": None}, {"api_mode": "chat_completions", "provider": "nous", "base_url": "https://inference-api.nousresearch.com/v1"}),
        ({"force": True, "focus_topic": None}, {"compressor": SimpleNamespace(name="custom_engine")}),
    ],
)
def test_manual_native_compaction_skips_ineligible_calls(kwargs, agent_overrides):
    called = False

    def fake_create(**_kw):
        nonlocal called
        called = True
        return SimpleNamespace(output=[])

    agent = _make_agent(responses_create=fake_create, **agent_overrides)
    result = try_native_manual_compaction(
        agent, _sample_messages(), system_message="System prompt", **kwargs,
    )
    assert result is None
    assert called is False


def test_manual_compaction_neither_sends_nor_summarizes_oversized_replay():
    from agent.encrypted_content import MAX_ENCRYPTED_CONTENT_CHARS, EncryptedContentTooLarge

    agent = _make_agent(responses_create=lambda **kw: pytest.fail("sent oversized request"))
    messages = _sample_messages()
    blob = "x" * (MAX_ENCRYPTED_CONTENT_CHARS + 1)
    messages[1]["codex_reasoning_items"] = [{"type": "compaction", "encrypted_content": blob}]
    dispatch = wrap_compress_with_native_manual(
        agent, lambda *_: pytest.fail("local fallback"), system_message="Sys", force=True, focus_topic=None,
    )
    with pytest.raises(EncryptedContentTooLarge):
        dispatch(messages)
    assert messages[1]["codex_reasoning_items"][0]["encrypted_content"] is blob


def test_native_compaction_rejects_an_oversized_replacement_before_promotion(monkeypatch, tmp_path):
    from agent.encrypted_content import EncryptedContentTooLarge
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setattr("agent.encrypted_content.MAX_ENCRYPTED_CONTENT_CHARS", 64)
    messages = _sample_messages()
    previous = {"type": "compaction", "encrypted_content": "previous"}
    messages[1]["codex_reasoning_items"] = [previous]
    sent = []

    def replace(**kwargs):
        sent.append(kwargs.get("input") or kwargs["extra_body"]["input"])
        item = SimpleNamespace(type="compaction", encrypted_content="x" * 65)
        return SimpleNamespace(status="completed", output=[item])

    agent = _make_agent(responses_create=replace)
    monkeypatch.setattr(agent.context_compressor, "compress", lambda *a, **kw: pytest.fail("local fallback"))
    with open_persistence(profile_scope(home=tmp_path)) as store:
        agent._session_db = agent.persistence = store
        seed_session(store, agent.session_id, "cli", model=agent.model)
        seed_messages(store, agent.session_id, *messages)
        before = conversation(store, agent.session_id)
        assert before[1]["codex_reasoning_items"] == [previous]
        with pytest.raises(EncryptedContentTooLarge, match="output"):
            compress_context(agent, messages, "Sys", force=True, focus_topic=None)
        assert conversation(store, agent.session_id) == before
    assert len(sent) == 1 and previous in sent[0]
    assert messages[1]["codex_reasoning_items"] == [previous]
    assert not agent.context_compressor.awaiting_real_usage_after_compression


def test_remote_encrypted_field_limit_never_falls_back_to_local_summary():
    def rejected(**kwargs):
        error = RuntimeError("Synthetic rejection")
        error.status_code = 400
        error.body = {"code": "string_above_max_length", "param": "input[1].encrypted_content"}
        raise error

    dispatch = wrap_compress_with_native_manual(
        _make_agent(responses_create=rejected), lambda *_: pytest.fail("local fallback"),
        system_message="Sys", force=True, focus_topic=None,
    )
    with pytest.raises(ValueError, match="encrypted_content"):
        dispatch(_sample_messages())


def test_manual_native_compaction_falls_back_on_error_empty_or_failed_status():
    def boom(**_kw):
        raise RuntimeError("400 unsupported compaction_trigger")

    agent_err = _make_agent(responses_create=boom)
    assert try_native_manual_compaction(
        agent_err, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None

    agent_empty = _make_agent(responses_create=lambda **_kw: SimpleNamespace(status="completed", output=[]))
    assert try_native_manual_compaction(
        agent_empty, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None

    # Failed/cancelled status with non-empty output items must fall back instead of raising.
    agent_failed = _make_agent(
        responses_create=lambda **_kw: SimpleNamespace(
            status="failed",
            error=SimpleNamespace(message="upstream server failure"),
            output=[SimpleNamespace(type="compaction", encrypted_content="partial_blob")],
        ),
    )
    assert try_native_manual_compaction(
        agent_failed, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None


def test_manual_native_compaction_interrupts_stalled_stream_and_closes_it():
    """Cancelling a blocked stream closes it via the cancel watcher thread and raises
    AuxiliaryExplicitCancellation promptly."""
    started = threading.Event()
    closed = threading.Event()
    cancel = threading.Event()

    class _StalledStream:
        def __iter__(self):
            return self

        def __next__(self):
            started.set()
            # Block until close() releases us (simulating a hung network read).
            closed.wait(timeout=5.0)
            raise RuntimeError("stream closed by watchdog")

        def close(self):
            closed.set()

    agent = _make_agent(responses_create=lambda **_kw: _StalledStream())
    fence = CompressionCommitFence()
    wrapped = wrap_compress_with_native_manual(
        agent, lambda m, **_kw: m, system_message="Sys", force=True, focus_topic=None,
    )

    def _trigger_cancel():
        assert started.wait(timeout=2.0)
        cancel.set()

    stopper = threading.Thread(target=_trigger_cancel, daemon=True)
    stopper.start()
    t0 = time.monotonic()
    with pytest.raises(AuxiliaryExplicitCancellation):
        _run_summary_dispatch(
            agent, _sample_messages(), wrapped, {},
            commit_fence=fence, attempt_generation=object(), hard_cancel_event=cancel,
        )
    elapsed = time.monotonic() - t0
    stopper.join(timeout=2.0)
    assert closed.is_set(), "Stalled stream was not closed on cancellation"
    assert elapsed < 3.0, f"Cancellation took too long ({elapsed:.2f}s)"


def test_manual_native_compaction_respects_pre_cancelled_guard():
    cancel = threading.Event()
    cancel.set()
    agent = _make_agent()
    with aux_interrupt_protection(cancel_check=cancel.is_set):
        with pytest.raises(AuxiliaryExplicitCancellation):
            try_native_manual_compaction(
                agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
            )


def test_native_manual_compaction_commits_with_real_session_db_without_would_grow(tmp_path):
    """With a real persistence store on a plain user/assistant chat (no tool results to trim), the
    attached checkpoint increases the local rough token estimate; _salvage_or_refuse_grown_transcript
    must exempt the native checkpoint commit instead of discarding it as would_grow."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=tmp_path)) as store:
        sid = "sess-real-db-native-manual"
        seed_session(store, sid, "cli", model="gpt-6.3-astra")
        msgs = _sample_messages()
        seed_messages(store, sid, *msgs)

        def fake_create(**_kwargs):
            return SimpleNamespace(
                status="completed",
                output=[
                    SimpleNamespace(
                        type="compaction",
                        id="cmp_real_db_1",
                        encrypted_content="enc_blob_real_db_" + ("A" * 4000),
                    ),
                ],
            )

        agent = _make_agent(responses_create=fake_create)
        agent.session_id = sid
        agent._session_db = agent.persistence = store

        after, _ = compress_context(agent, msgs, "System prompt", force=True, focus_topic=None)
        assert getattr(agent.context_compressor, "_last_compress_refused_would_grow", False) is False
        assert len(after) == len(msgs)
        persisted = conversation(store, sid)
        assert len(persisted) == len(msgs)
        items = persisted[-1].get("codex_reasoning_items") or []
        assert any(
            i.get("type") == "compaction" and str(i.get("encrypted_content", "")).startswith("enc_blob_real_db_")
            for i in items
        )


def test_manual_native_compaction_rejects_incomplete_and_guards_setup_and_slotted_engine():
    # Incomplete response with partial checkpoint must fall back (None).
    agent_incomplete = _make_agent(
        responses_create=lambda **_kw: SimpleNamespace(
            status="incomplete",
            output=[SimpleNamespace(type="compaction", encrypted_content="partial_incomplete_blob")],
        ),
    )
    assert try_native_manual_compaction(
        agent_incomplete, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None

    # Setup/transport failure before responses.create must fall back (None), never raise.
    agent_bad_transport = _make_agent()
    agent_bad_transport._get_transport = lambda: (_ for _ in ()).throw(RuntimeError("transport broken"))
    assert try_native_manual_compaction(
        agent_bad_transport, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None

    # Slotted custom ContextEngine (no __dict__) must not crash inside wrap_compress_with_native_manual.
    class _SlottedEngine:
        __slots__ = ("called",)

        def __init__(self):
            self.called = False

        def compress(self, msgs, **_kw):
            self.called = True
            return msgs

    slotted = _SlottedEngine()
    agent_slotted = _make_agent(compressor=slotted)
    wrapped = wrap_compress_with_native_manual(
        agent_slotted, slotted.compress, system_message="Sys", force=True, focus_topic=None,
    )
    out = wrapped(_sample_messages())
    assert slotted.called is True
    assert len(out) == 4


def test_manual_native_compaction_rejects_truncated_stream_and_missing_status():
    # Stream ending after output_item.done without response.completed must fall back (None).
    truncated_events = [
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(type="compaction", id="cmp_trunc", encrypted_content="trunc_blob"),
        ),
    ]
    agent_trunc = _make_agent(responses_create=lambda **_kw: iter(truncated_events))
    assert try_native_manual_compaction(
        agent_trunc, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None

    # Response missing status must fall back (None).
    agent_no_status = _make_agent(
        responses_create=lambda **_kw: SimpleNamespace(
            output=[SimpleNamespace(type="compaction", encrypted_content="no_status_blob")],
        ),
    )
    assert try_native_manual_compaction(
        agent_no_status, _sample_messages(), system_message="Sys", force=True, focus_topic=None,
    ) is None
