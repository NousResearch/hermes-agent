"""Tests for the in-turn compaction convergence guard.

A turn whose context is compacted repeatedly can keep gathering evidence and never
answer: every compaction boundary resets the model's "I have enough" state. The
guard counts compactions inside a time window and, once the limit is reached,
attaches an explicit convergence directive to the compaction handoff carrier so the
model stops verifying "one more thing" and answers with what it already has.
"""

from unittest.mock import patch

import pytest

from agent.context_compressor import ContextCompressor, _SUMMARY_END_MARKER
from session_rules.turns import (
    COMPRESSION_CONVERGENCE_DIRECTIVE,
    COMPRESSION_LOOP_LIMIT,
    COMPRESSION_LOOP_WINDOW_SECONDS,
)


def _make_compressor():
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        return ContextCompressor(model="test", quiet_mode=True)


def _carrier():
    """A compressed-message carrier that carries the summary end marker."""
    return [{"role": "user", "content": f"[summary]\n{_SUMMARY_END_MARKER}\n"}]


def _text(msg):
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


class TestCompressionConvergenceGuard:
    def test_below_limit_attaches_nothing(self):
        c = _make_compressor()
        c._note_compression_event()
        c._note_compression_event()
        assert c._compression_loop_count() == 2
        assert COMPRESSION_LOOP_LIMIT >= 3, "the guard must allow a couple of compactions first"

        msgs = _carrier()
        assert c._inject_convergence_directive(msgs) == 0
        assert "[CONVERGENCE REQUIRED]" not in _text(msgs[0])

    def test_at_limit_attaches_directive_to_the_carrier(self):
        c = _make_compressor()
        for _ in range(COMPRESSION_LOOP_LIMIT):
            c._note_compression_event()
        assert c._compression_loop_count() == COMPRESSION_LOOP_LIMIT

        msgs = _carrier()
        assert c._inject_convergence_directive(msgs) == 1
        text = _text(msgs[0])
        assert "[CONVERGENCE REQUIRED]" in text
        assert str(COMPRESSION_LOOP_LIMIT) in text
        # The directive must land AFTER the end marker so it sits in the live
        # region the model is told to obey, while the summary above stays
        # reference-only.
        assert text.index(_SUMMARY_END_MARKER) < text.index("[CONVERGENCE REQUIRED]")

    def test_directive_is_not_attached_twice(self):
        c = _make_compressor()
        for _ in range(COMPRESSION_LOOP_LIMIT):
            c._note_compression_event()

        msgs = _carrier()
        assert c._inject_convergence_directive(msgs) == 1
        first = _text(msgs[0])
        assert c._inject_convergence_directive(msgs) == 0
        assert _text(msgs[0]) == first, "the directive must be idempotent"

    def test_count_ignores_compressions_outside_the_window(self):
        c = _make_compressor()
        base = 1000.0
        with patch("agent.context_compressor.time.monotonic") as mono:
            mono.return_value = base
            c._note_compression_event()
            # Well past the window: the old event must not keep the count up.
            mono.return_value = base + COMPRESSION_LOOP_WINDOW_SECONDS + 1
            c._note_compression_event()
        assert c._compression_loop_count() == 1

    def test_no_carrier_leaves_the_directive_unattached(self):
        c = _make_compressor()
        for _ in range(COMPRESSION_LOOP_LIMIT):
            c._note_compression_event()
        # No message carries the end marker, so there is nowhere to attach it.
        assert c._inject_convergence_directive([{"role": "user", "content": "plain"}]) == 0

    def test_directive_text_names_the_window(self):
        assert "{count}" in COMPRESSION_CONVERGENCE_DIRECTIVE
        assert "{window_minutes}" in COMPRESSION_CONVERGENCE_DIRECTIVE
        rendered = COMPRESSION_CONVERGENCE_DIRECTIVE.format(
            count=3, window_minutes=COMPRESSION_LOOP_WINDOW_SECONDS // 60)
        assert "3" in rendered
        assert str(COMPRESSION_LOOP_WINDOW_SECONDS // 60) in rendered


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
