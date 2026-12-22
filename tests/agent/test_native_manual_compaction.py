"""Unit tests for manual /compress native compaction via Responses compaction_trigger.

The usage tests pin #172378's native-compaction gap: the full-transcript compaction request is billed
like any compression call, so it reports through ``pre/post_auxiliary_call`` and the session ledger.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from agent.api_request_hooks import ApiRequestHooksMixin
from agent.aux_accounting import reset_accounting_context, set_accounting_context
from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection
from agent.context_compressor import ContextCompressor
from agent.conversation_compression import (
    CompressionCommitFence,
    _run_summary_dispatch,
    _working_attempt_is_current,
    compress_context,
)
from agent.native_manual_compaction import (
    try_native_manual_compaction,
    wrap_compress_with_native_manual,
)
from agent.transports.codex import ResponsesApiTransport
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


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
    agent = SimpleNamespace(
        model=model,
        provider=provider,
        base_url=base_url,
        api_mode=api_mode,
        codex_responses_native_compaction=native_mode,
        codex_responses_compact_threshold=None,
        compression_enabled=compression_enabled,
        compression_checkpoint_required=checkpoint_required,
        compression_in_place=True,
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
        _retain_seeded_system_prompt=True,
        _invalidate_system_prompt=lambda: None,
        _build_system_prompt=lambda **_kw: "System prompt",
        _clear_preflight_cache=lambda: None,
        _notify_context_engine_compression=lambda *_a, **_kw: None,
        _is_using_custom_context_engine=False,
        _ephemeral_system_prompt=None,
        _prompt_builder_snapshot=None,
        commit_memory_session=lambda *_a, **_kw: None,
        _db_message_count=0,
        _last_flushed_message_count=0,
    )
    # The real agent's normalized usage view (provider/api_mode-shaped), as hook payloads carry it.
    agent._usage_summary_for_api_request_hook = (
        lambda response: ApiRequestHooksMixin._usage_summary_for_api_request_hook(agent, response))
    return agent


def _sample_messages() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Remember canary code DELTA-42 and inspect hermes_state.py."},
        {"role": "assistant", "content": "Inspecting hermes_state.py now."},
        {"role": "user", "content": "Check WAL checkpoints too — canary SECOND-ASK-99."},
        {"role": "assistant", "content": "Checked WAL checkpoints."},
    ]


def test_manual_native_compaction_preserves_plaintext_and_replays_checkpoint():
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
        agent, msgs, system_message="System prompt", force=True, focus_topic=None,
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


@pytest.mark.parametrize(
    ("kwargs", "agent_overrides"),
    [
        ({"force": False, "focus_topic": None}, {}),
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


# --- usage observability -------------------------------------------------------------------------

# Responses-shaped usage: input_tokens INCLUDES the 800 cached tokens; 30 of the 50 output are reasoning.
_USAGE = SimpleNamespace(
    input_tokens=1000, output_tokens=50, total_tokens=1050,
    input_tokens_details=SimpleNamespace(cached_tokens=800),
    output_tokens_details=SimpleNamespace(reasoning_tokens=30),
)
_EXPECTED_TOKENS = {"input_tokens": 200, "cache_read_tokens": 800, "output_tokens": 50, "reasoning_tokens": 30}


def _completed(*, checkpoint: bool = True) -> SimpleNamespace:
    output = [SimpleNamespace(type="compaction", id="cmp_u", encrypted_content="enc_usage_blob")] if checkpoint else []
    return SimpleNamespace(status="completed", model="gpt-6.3-astra", output=output, usage=_USAGE)


@pytest.fixture
def observer(monkeypatch):
    """Every model-call event a plugin can subscribe to, in firing order."""
    mgr = PluginManager()
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    ctx = PluginContext(PluginManifest(name="usage-observer", source="user"), mgr)
    fired: list[tuple[str, dict[str, Any]]] = []
    for name in ("pre_auxiliary_call", "post_auxiliary_call", "pre_api_request", "post_api_request"):
        ctx.register_hook(name, lambda _name=name, **kw: fired.append((_name, kw)))
    return fired


@pytest.mark.parametrize("checkpoint", [True, False], ids=["checkpoint", "no_checkpoint_fallback"])
def test_native_compaction_reports_one_compression_aux_call(observer, checkpoint):
    """The billed attempt is reported once, as ``compression``, with Responses usage buckets intact, and
    no opaque checkpoint in the payload; an attempt that yields no checkpoint was still billed."""
    agent = _make_agent(responses_create=lambda **_kw: _completed(checkpoint=checkpoint))

    result = try_native_manual_compaction(agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None)

    assert (result is not None) is checkpoint
    assert [name for name, _ in observer] == ["pre_auxiliary_call", "post_auxiliary_call"]
    pre, post = observer[0][1], observer[1][1]
    assert pre["aux_task"] == post["aux_task"] == "compression"
    assert pre["api_request_id"].startswith("aux-") and post["api_request_id"] == pre["api_request_id"]
    assert pre["api_mode"] == "codex_responses" and pre["provider"] == "openai-codex"
    assert pre["request_messages"][-1] == {"type": "compaction_trigger"}  # the native compaction request itself
    assert post["outcome"] == "success" and post["error"] is None
    assert {k: post["usage"][k] for k in _EXPECTED_TOKENS} == _EXPECTED_TOKENS
    assert "enc_usage_blob" not in repr(post)


@pytest.mark.parametrize(("create", "outcome"), [
    (lambda **_kw: (_ for _ in ()).throw(RuntimeError("503 upstream")), "failed"),
    (lambda **_kw: iter([SimpleNamespace(type="response.output_item.done", item=SimpleNamespace(type="message"))]),
     "failed"),
    (lambda **_kw: SimpleNamespace(model="gpt-6.3-astra", output=[], usage=_USAGE), "failed"),
], ids=["provider_error", "stream_ended_before_completed", "response_without_status"])
def test_native_compaction_failed_attempt_reports_unknown_usage(observer, create, outcome):
    """A failed or truncated attempt, or a reply with no terminal status, closes its pair with the error and
    ``usage=None`` (unknown, never 0)."""
    agent = _make_agent(responses_create=create)

    assert try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None) is None

    assert [name for name, _ in observer] == ["pre_auxiliary_call", "post_auxiliary_call"]
    post = observer[1][1]
    assert post["outcome"] == outcome and post["error"] and post["usage"] is None


def test_native_compaction_cancellation_closes_the_attempt_as_cancelled(observer):
    cancel = threading.Event()

    def create(**_kw):
        cancel.set()
        return iter(())

    agent = _make_agent(responses_create=create)
    with aux_interrupt_protection(cancel_check=cancel.is_set):
        with pytest.raises(AuxiliaryExplicitCancellation):
            try_native_manual_compaction(agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None)

    assert [name for name, _ in observer] == ["pre_auxiliary_call", "post_auxiliary_call"]
    assert observer[1][1]["outcome"] == "cancelled" and observer[1][1]["usage"] is None


def test_raising_usage_observer_does_not_change_native_compaction(monkeypatch):
    mgr = PluginManager()
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    ctx = PluginContext(PluginManifest(name="broken-observer", source="user"), mgr)

    def boom(**_kw):
        raise RuntimeError("observer exploded")

    ctx.register_hook("pre_auxiliary_call", boom)
    ctx.register_hook("post_auxiliary_call", boom)
    agent = _make_agent(responses_create=lambda **_kw: _completed())

    compacted = try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None)

    assert compacted is not None and compacted[-1]["codex_reasoning_items"][0]["encrypted_content"] == "enc_usage_blob"


def _usage_store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    return open_persistence(profile_scope(home=tmp_path))


@pytest.mark.parametrize("checkpoint", [True, False], ids=["checkpoint", "no_checkpoint_fallback"])
def test_native_compaction_records_billed_usage_in_the_session_ledger(tmp_path, checkpoint):
    from tests.fixtures.storage_seed import seed_session

    with _usage_store(tmp_path) as store:
        seed_session(store, "s-native", "cli", model="gpt-6.3-astra")
        agent = _make_agent(responses_create=lambda **_kw: _completed(checkpoint=checkpoint))
        token = set_accounting_context(store, "s-native", persistence=store)
        try:
            try_native_manual_compaction(agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None)
        finally:
            reset_accounting_context(token)

        row = store.usage.auxiliary_usage_by_task("s-native")["compression"]
    assert row.api_call_count == 1
    assert {k: getattr(row.tokens, k) for k in _EXPECTED_TOKENS} == _EXPECTED_TOKENS


def test_manual_compress_outside_a_turn_records_its_usage(tmp_path):
    """``/compress`` runs from a slash command, outside any agent turn: the session it compresses is
    still the one billed for the summary call."""
    from tests.fixtures.storage_seed import seed_messages, seed_session

    from agent.conversation_compression_manual import CompressRequest, compress_now

    with _usage_store(tmp_path) as store:
        sid = "s-manual"
        seed_session(store, sid, "cli", model="gpt-6.3-astra")
        msgs = _sample_messages()
        seed_messages(store, sid, *msgs)
        agent = _make_agent(responses_create=lambda **_kw: _completed())
        agent.session_id = sid
        agent._session_db = agent.persistence = store
        agent._compress_context = lambda m, system_message, **kw: compress_context(agent, m, system_message, **kw)

        result = compress_now(agent, msgs, CompressRequest(), system_message="Sys")

        assert result.status == "compressed"
        row = store.usage.auxiliary_usage_by_task(sid)["compression"]
    assert {k: getattr(row.tokens, k) for k in _EXPECTED_TOKENS} == _EXPECTED_TOKENS


def _terminal_stream(status: str):
    item = SimpleNamespace(type="compaction", id="cmp_t", encrypted_content="enc_partial_blob")
    return iter([
        SimpleNamespace(type="response.output_item.done", item=item),
        SimpleNamespace(type=f"response.{status}", response=SimpleNamespace(status=status, usage=_USAGE, id="resp_t")),
    ])


def _terminal_object(status: str) -> SimpleNamespace:
    item = SimpleNamespace(type="compaction", id="cmp_t", encrypted_content="enc_partial_blob")
    return SimpleNamespace(status=status, model="gpt-6.3-astra", output=[item], usage=_USAGE)


@pytest.mark.parametrize("status", ["incomplete", "failed"])
@pytest.mark.parametrize("shape", [_terminal_stream, _terminal_object], ids=["streamed", "materialized"])
def test_uncompleted_terminal_response_rejects_its_checkpoint_but_records_its_usage(tmp_path, observer, shape, status):
    """A response the provider ended ``incomplete``/``failed`` was billed and reported its usage: its checkpoint
    is rejected (local fallback) but the usage is not, and the streamed and materialized shapes agree."""
    from tests.fixtures.storage_seed import seed_session

    with _usage_store(tmp_path) as store:
        seed_session(store, "s-terminal", "cli", model="gpt-6.3-astra")
        agent = _make_agent(responses_create=lambda **_kw: shape(status))
        token = set_accounting_context(store, "s-terminal", persistence=store)
        try:
            result = try_native_manual_compaction(
                agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None)
        finally:
            reset_accounting_context(token)
        row = store.usage.auxiliary_usage_by_task("s-terminal").get("compression")

    assert result is None
    assert [name for name, _ in observer] == ["pre_auxiliary_call", "post_auxiliary_call"]
    post = observer[1][1]
    assert post["outcome"] == "failed" and status in post["error"]
    assert {k: post["usage"][k] for k in _EXPECTED_TOKENS} == _EXPECTED_TOKENS
    assert "enc_partial_blob" not in repr(post)
    assert row is not None and row.api_call_count == 1
    assert {k: getattr(row.tokens, k) for k in _EXPECTED_TOKENS} == _EXPECTED_TOKENS


def test_unrecognized_response_status_never_reaches_the_hook_error(observer):
    """A materialized reply's ``status`` is provider text: the post hook's error names only known statuses."""
    agent = _make_agent(responses_create=lambda **_kw: _terminal_object("queued\nINJECTED"))

    assert try_native_manual_compaction(
        agent, _sample_messages(), system_message="Sys", force=True, focus_topic=None) is None

    post = observer[1][1]
    assert post["outcome"] == "failed" and post["error"].endswith("not completed")
    assert "INJECTED" not in repr(post)
