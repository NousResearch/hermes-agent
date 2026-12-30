"""Structural no-op backoff (#93022).

A compression attempt that finds nothing eligible inside the protection
window (too few messages / empty window / post-handoff residue) is "nothing
to compress right now", not an ineffective attempt: it must defer retries
transiently instead of arming the permanent anti-thrash breaker, so a short
session can still auto-compact after it grows real compressible material.
"""

from unittest.mock import patch

from agent.compaction.context_compressor import ContextCompressor


def _compressor(protect_first_n: int = 1) -> ContextCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100000):
        return ContextCompressor(
            model="test/model",
            threshold_percent=0.85,
            protect_first_n=protect_first_n,
            protect_last_n=1,
            quiet_mode=True,
        )


def test_no_compressible_window_backs_off_without_strike():
    """Transcript inside the tail budget -> backoff, breaker untouched."""
    compressor = _compressor()
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "turn one"},
        {"role": "assistant", "content": "answer one"},
        {"role": "user", "content": "turn two"},
        {"role": "assistant", "content": "answer two"},
        {"role": "user", "content": "turn three"},
        {"role": "assistant", "content": "answer three"},
        {"role": "user", "content": "latest request in protected tail"},
    ]

    with patch.object(compressor, "_find_tail_cut_by_tokens", return_value=2):
        result = compressor.compress(messages, current_tokens=90_000)

    assert result == messages
    assert compressor._ineffective_compression_count == 0
    assert compressor._structural_no_op_backoff_until > 0.0
    telemetry = compressor._last_compression_telemetry or {}
    assert telemetry.get("failure_class") == "no_compressible_window"
