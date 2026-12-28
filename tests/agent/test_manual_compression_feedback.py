"""Behavioral coverage for manual compression status messages."""

from types import SimpleNamespace

from agent.compaction.manual_compression_feedback import (
    CompressionOutcome,
    summarize_manual_compression,
)


def _messages(count: int) -> list[dict[str, str]]:
    return [
        {"role": "user" if index % 2 == 0 else "assistant", "content": str(index)}
        for index in range(count)
    ]


def test_failure_reason_redaction_is_forced_at_ui_boundary(monkeypatch):
    messages = _messages(12)
    fake_secret = "sk-proj-" + "X" * 40
    state = SimpleNamespace(
        _last_compress_aborted=True,
        _last_summary_fallback_used=False,
        _last_summary_error=f"provider rejected OPENAI_API_KEY={fake_secret}",
    )
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False, raising=False)

    feedback = summarize_manual_compression(
        messages,
        list(messages),
        120_000,
        120_000,
        compression_state=state,
    )

    assert fake_secret not in feedback["note"]
    assert "OPENAI_API_KEY=" in feedback["note"]


def test_fallback_compression_reports_dropped_message_count():
    before = _messages(12)
    after = before[:2] + before[-2:]
    state = SimpleNamespace(
        _last_compress_aborted=False,
        _last_summary_fallback_used=True,
        _last_summary_dropped_count=8,
        _last_summary_error="summary provider returned an invalid response",
    )

    feedback = summarize_manual_compression(
        before,
        after,
        120_000,
        40_000,
        compression_state=state,
    )

    assert feedback["aborted"] is False
    assert feedback["fallback_used"] is True
    assert "12" in feedback["headline"] and "4" in feedback["headline"]
    assert "8" in feedback["note"]
    assert "invalid response" in feedback["note"]


def test_native_checkpoint_feedback_does_not_report_transcript_estimate_as_request_size():
    before = _messages(8)
    after = [dict(message) for message in before]
    after[-1]["codex_reasoning_items"] = [{"type": "compaction", "encrypted_content": "checkpoint"}]

    feedback = summarize_manual_compression(
        before,
        after,
        1_391_810,
        1_391_817,
        outcome=CompressionOutcome.committed(
            SimpleNamespace(), SimpleNamespace(messages_before_compression=before, messages=before, compressed=after),
        ),
    )

    assert feedback["noop"] is False
    assert feedback["headline"] == "Native compaction succeeded: checkpoint saved"
    assert "Plaintext history was retained" in feedback["note"]
    assert feedback["token_line"] == "Effective request size will be available after the next provider response."
    assert "1,391,810" not in feedback["token_line"]
    assert "1,391,817" not in feedback["token_line"]


def test_unadopted_native_checkpoint_keeps_current_request_estimate():
    before = _messages(8)
    after = [dict(message) for message in before]
    after[-1]["codex_reasoning_items"] = [{"type": "compaction", "encrypted_content": "checkpoint"}]

    feedback = summarize_manual_compression(
        before,
        after,
        1_391_810,
        1_391_817,
        outcome=CompressionOutcome("committed", saved_not_adopted=True, native_checkpoint=True),
    )

    assert feedback["headline"] == "Compressed and saved"
    assert feedback["token_line"] == "Approx request size: ~1,391,817 tokens (unchanged)"


