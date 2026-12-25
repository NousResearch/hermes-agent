"""Tests that summary_network_failure defers instead of exhausting compression (#176344)."""

from __future__ import annotations

from types import SimpleNamespace

from agent.conversation_compression import compression_blocked_transiently


def test_network_failure_counts_as_transient_block():
    agent = SimpleNamespace(
        _compression_blocked_transient=None,
        context_compressor=SimpleNamespace(_last_summary_network_failure=True),
    )
    assert compression_blocked_transiently(agent) is True


def test_no_network_failure_and_no_signal_is_not_transient():
    agent = SimpleNamespace(
        _compression_blocked_transient=None,
        context_compressor=SimpleNamespace(_last_summary_network_failure=False),
    )
    assert compression_blocked_transiently(agent) is False
