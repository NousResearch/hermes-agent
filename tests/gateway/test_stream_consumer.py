"""Tests for GatewayStreamConsumer — media directive stripping in streaming."""

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.think_scrubber import THINK_TAG_NAMES
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig




# ── _clean_for_display unit tests ────────────────────────────────────────


class TestCleanForDisplay:
    """Verify MEDIA: directives and internal markers are stripped from display text."""

    def test_media_tag_single_quoted_stripped(self):
        """A single-quote-wrapped tag matches the known-ext cleanup pattern
        and is removed (delivery attempts it too — consistent)."""
        result = GatewayStreamConsumer._clean_for_display(
            "Result: 'MEDIA:/path/file.png'"
        )
        assert "MEDIA:" not in result

    def test_media_tag_double_quoted_json_context_stays_visible(self):
        """A double-quoted tag preceded by a colon sits in a JSON value
        context (#34375): extract_media masks it and never delivers, so
        display keeps it visible too instead of silently hiding a tag that
        produced no attachment (display/delivery consistency)."""
        result = GatewayStreamConsumer._clean_for_display(
            'Result: "MEDIA:/path/file.png"'
        )
        assert '"MEDIA:/path/file.png"' in result


    def test_media_tag_in_backticks_bogus_path_stays_visible(self):
        """A backtick-wrapped tag with a non-existent path is an inline-code
        example: extract_media does NOT deliver it, so display must not
        silently strip it either (display/delivery consistency, #16434)."""
        result = GatewayStreamConsumer._clean_for_display(
            "Result: `MEDIA:/path/file.png`"
        )
        assert "`MEDIA:/path/file.png`" in result

    def test_audio_as_voice_stripped(self):
        """[[audio_as_voice]] directive is removed."""
        text = "[[audio_as_voice]]\nMEDIA:/tmp/voice.ogg"
        result = GatewayStreamConsumer._clean_for_display(text)
        assert "[[audio_as_voice]]" not in result
        assert "MEDIA:" not in result


# ── Integration: _send_or_edit strips MEDIA: ─────────────────────────────


class TestFinalizeCapabilityGate:
    """Verify REQUIRES_EDIT_FINALIZE gates the redundant final edit.

    Platforms that don't need an explicit finalize signal (Telegram,
    Slack, Matrix, …) should skip the redundant final edit when the
    mid-stream edit already delivered the final content.  Platforms that
    *do* need it (DingTalk AI Cards) must always receive a finalize=True
    edit at the end of the stream.
    """

    @pytest.mark.asyncio
    async def test_identical_text_skip_respects_adapter_flag(self):
        """_send_or_edit short-circuits identical-text only when the
        adapter doesn't require an explicit finalize signal."""
        # Adapter without finalize requirement — should skip identical edit.
        plain = MagicMock()
        plain.REQUIRES_EDIT_FINALIZE = False
        plain.send = AsyncMock(return_value=SimpleNamespace(
            success=True, message_id="m1",
        ))
        plain.edit_message = AsyncMock()
        plain.MAX_MESSAGE_LENGTH = 4096
        c1 = GatewayStreamConsumer(plain, "chat_1")
        await c1._send_or_edit("hello")  # first send
        await c1._send_or_edit("hello", finalize=True)  # identical → skip
        plain.edit_message.assert_not_called()

        # Adapter that requires finalize — must still fire the edit.
        picky = MagicMock()
        picky.REQUIRES_EDIT_FINALIZE = True
        picky.send = AsyncMock(return_value=SimpleNamespace(
            success=True, message_id="m1",
        ))
        picky.edit_message = AsyncMock(return_value=SimpleNamespace(
            success=True, message_id="m1",
        ))
        picky.MAX_MESSAGE_LENGTH = 4096
        c2 = GatewayStreamConsumer(picky, "chat_1")
        await c2._send_or_edit("hello")
        await c2._send_or_edit("hello", finalize=True)
        # Finalize edit must go through even on identical content.
        picky.edit_message.assert_called_once()
        assert picky.edit_message.call_args[1]["finalize"] is True


class TestEditMessageFinalizeSignature:
    """Every concrete platform adapter must accept the ``finalize`` kwarg.

    stream_consumer._send_or_edit always passes ``finalize=`` to
    ``adapter.edit_message(...)`` (see gateway/stream_consumer.py).  An
    adapter that overrides edit_message without accepting finalize raises
    TypeError the first time streaming hits a segment break or final edit.
    Guard the contract with an explicit signature check so it cannot
    silently regress — existing tests use MagicMock which swallows any
    kwarg and cannot catch this.
    """

    @pytest.mark.parametrize(
        "module_path,class_name",
        [
            ("plugins.platforms.telegram.adapter", "TelegramAdapter"),
            ("plugins.platforms.discord.adapter", "DiscordAdapter"),
            ("plugins.platforms.slack.adapter", "SlackAdapter"),
            ("plugins.platforms.matrix.adapter", "MatrixAdapter"),
            ("plugins.platforms.mattermost.adapter", "MattermostAdapter"),
            ("plugins.platforms.whatsapp.adapter", "WhatsAppAdapter"),
        ],
    )
    def test_edit_message_accepts_finalize(self, module_path, class_name):
        import inspect

        module = pytest.importorskip(module_path)
        cls = getattr(module, class_name)
        params = inspect.signature(cls.edit_message).parameters
        assert "finalize" in params, (
            f"{class_name}.edit_message must accept 'finalize' kwarg; "
            f"stream_consumer._send_or_edit passes it unconditionally"
        )


class TestSubFloorFirstSend:

    @pytest.mark.asyncio
    async def test_short_text_with_cursor_skips_new_message(self):
        """Short text + cursor should not create a standalone new message.

        During rapid tool-calling the model often emits 1-2 tokens before
        switching to tool calls.  Sending 'I ▉' as a new message risks
        leaving the cursor permanently visible if the follow-up edit is
        rate-limited.  The guard should skip the first send and let the
        text accumulate into the next segment.
        """
        adapter = MagicMock()
        adapter.send = AsyncMock()
        adapter.MAX_MESSAGE_LENGTH = 4096

        consumer = GatewayStreamConsumer(
            adapter,
            "chat_123",
            StreamConsumerConfig(cursor=" ▉"),
        )
        # No message_id yet (first send) — short text + cursor should be skipped
        assert consumer._message_id is None
        result = await consumer._send_or_edit("I ▉")
        assert result is True
        adapter.send.assert_not_called()

        # 3 chars is still under the threshold
        result = await consumer._send_or_edit("Hi! ▉")
        assert result is True
        adapter.send.assert_not_called()


# ── Integration: full stream run ─────────────────────────────────────────


class TestStreamRunMediaStripping:
    """End-to-end: deltas with MEDIA: produce clean visible text."""

    @pytest.mark.asyncio
    async def test_stream_with_media_tag(self):
        """Full stream run strips MEDIA: from the final visible message."""
        adapter = MagicMock()
        send_result = SimpleNamespace(success=True, message_id="msg_1")
        edit_result = SimpleNamespace(success=True)
        adapter.send = AsyncMock(return_value=send_result)
        adapter.edit_message = AsyncMock(return_value=edit_result)
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Feed deltas
        consumer.on_delta("Here is your generated image\n")
        consumer.on_delta("MEDIA:/home/user/.hermes/cache/images/abc123.png")
        consumer.finish()

        await consumer.run()

        # Verify the final text sent/edited doesn't contain MEDIA:
        all_calls = []
        for call in adapter.send.call_args_list:
            all_calls.append(call[1].get("content", ""))
        for call in adapter.edit_message.call_args_list:
            all_calls.append(call[1].get("content", ""))

        for sent_text in all_calls:
            assert "MEDIA:" not in sent_text, f"MEDIA: leaked into display: {sent_text!r}"

        assert consumer.already_sent


class TestBeforeFinalizeHook:
    """Verify the optional pre-finalize hook fires at the right time."""

    @pytest.mark.asyncio
    async def test_hook_runs_before_finalize_edit(self):
        """Adapters that require finalize should pause typing before the edit."""
        events = []
        adapter = MagicMock()
        adapter.REQUIRES_EDIT_FINALIZE = True
        adapter.send = AsyncMock(
            side_effect=lambda **_kw: (
                events.append("send"),
                SimpleNamespace(success=True, message_id="msg_1"),
            )[1]
        )
        adapter.edit_message = AsyncMock(
            side_effect=lambda **_kw: (
                events.append("edit"),
                SimpleNamespace(success=True, message_id="msg_1"),
            )[1]
        )
        adapter.MAX_MESSAGE_LENGTH = 4096

        consumer = GatewayStreamConsumer(
            adapter,
            "chat_123",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5),
            on_before_finalize=lambda: events.append("pause"),
        )
        consumer.on_delta("Hello")
        consumer.finish()

        await consumer.run()

        assert events == ["send", "pause", "edit"]


# ── Segment break (tool boundary) tests ──────────────────────────────────


class TestSegmentBreakOnToolBoundary:
    """Verify that on_delta(None) finalizes the current message and starts a
    new one so the final response appears below tool-progress messages."""


    @pytest.mark.asyncio
    async def test_segment_break_removes_cursor(self):
        """The finalized segment message should not have a cursor."""
        adapter = MagicMock()
        send_result = SimpleNamespace(success=True, message_id="msg_1")
        edit_result = SimpleNamespace(success=True)
        adapter.send = AsyncMock(return_value=send_result)
        adapter.edit_message = AsyncMock(return_value=edit_result)
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=" ▉")
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        consumer.on_delta("Thinking...")
        consumer.on_delta(None)
        consumer.on_delta("Done.")
        consumer.finish()

        await consumer.run()

        # The first segment should have been finalized without cursor.
        # Check all edit_message calls + the initial send for the first segment.
        # The last state of msg_1 should NOT have the cursor.
        all_texts = []
        for call in adapter.send.call_args_list:
            all_texts.append(call[1].get("content", ""))
        for call in adapter.edit_message.call_args_list:
            all_texts.append(call[1].get("content", ""))

        # Find the text(s) that contain "Thinking" — the finalized version
        # should not have the cursor.
        thinking_texts = [t for t in all_texts if "Thinking" in t]
        assert thinking_texts, "Expected at least one message with 'Thinking'"
        # The LAST occurrence is the finalized version
        assert "▉" not in thinking_texts[-1], (
            f"Cursor found in finalized segment: {thinking_texts[-1]!r}"
        )


    @pytest.mark.asyncio
    async def test_segment_break_clears_failed_edit_fallback_state(self):
        """A tool boundary after edit failure must flush the undelivered tail
        without duplicating the prefix the user already saw (#8124)."""
        adapter = MagicMock()
        send_results = [
            SimpleNamespace(success=True, message_id="msg_1"),
            SimpleNamespace(success=True, message_id="msg_2"),
            SimpleNamespace(success=True, message_id="msg_3"),
        ]
        adapter.send = AsyncMock(side_effect=send_results)
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=False, error="flood_control:6"))
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=" ▉")
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        consumer.on_delta("Hello")
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.08)
        consumer.on_delta(" world")
        await asyncio.sleep(0.08)
        consumer.on_delta(None)
        consumer.on_delta("Next segment")
        consumer.finish()
        await task

        sent_texts = [call[1]["content"] for call in adapter.send.call_args_list]
        # The undelivered "world" tail must reach the user, and the next
        # segment must not duplicate "Hello" that was already visible.
        assert sent_texts == ["Hello ▉", "world", "Next segment"]

    @pytest.mark.asyncio
    async def test_segment_break_after_mid_stream_edit_failure_preserves_tail(self):
        """Regression for #8124: when an earlier edit succeeded but later edits
        fail (persistent flood control) and a tool boundary arrives before the
        fallback threshold is reached, the pre-boundary tail must still be
        delivered — not silently dropped by the segment reset."""
        adapter = MagicMock()
        # msg_1 for the initial partial, msg_2 for the flushed tail,
        # msg_3 for the post-boundary segment.
        send_results = [
            SimpleNamespace(success=True, message_id="msg_1"),
            SimpleNamespace(success=True, message_id="msg_2"),
            SimpleNamespace(success=True, message_id="msg_3"),
        ]
        adapter.send = AsyncMock(side_effect=send_results)

        # First two edits succeed, everything after fails with flood control
        # — simulating Telegram's "edit once then get rate-limited" pattern.
        edit_results = [
            SimpleNamespace(success=True),   # "Hello world ▉"  — succeeds
            SimpleNamespace(success=False, error="flood_control:6.0"),  # "Hello world more ▉" — flood triggered
            SimpleNamespace(success=False, error="flood_control:6.0"),  # finalize edit at segment break
            SimpleNamespace(success=False, error="flood_control:6.0"),  # cursor-strip attempt
        ]
        adapter.edit_message = AsyncMock(side_effect=edit_results + [edit_results[-1]] * 10)
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=" ▉")
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        consumer.on_delta("Hello")
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.08)
        consumer.on_delta(" world")
        await asyncio.sleep(0.08)
        consumer.on_delta(" more")
        await asyncio.sleep(0.08)
        consumer.on_delta(None)  # tool boundary
        consumer.on_delta("Here is the tool result.")
        consumer.finish()
        await task

        sent_texts = [call[1]["content"] for call in adapter.send.call_args_list]
        # "more" must have been delivered, not dropped.
        all_text = " ".join(sent_texts)
        assert "more" in all_text, (
            f"Pre-boundary tail 'more' was silently dropped: sends={sent_texts}"
        )
        # Post-boundary text must also reach the user.
        assert "Here is the tool result." in all_text


    @pytest.mark.asyncio
    async def test_fallback_final_sends_full_text_at_tool_boundary(self):
        """After a tool call, the streamed prefix is stale (from the pre-tool
        segment).  _send_fallback_final must still send the post-tool response
        even when continuation_text calculates as empty (#10807)."""
        adapter = MagicMock()
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_1"),
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True),
        )
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Simulate a pre-tool streamed segment that becomes the visible prefix
        pre_tool_text = "I'll run that code now."
        consumer.on_delta(pre_tool_text)
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.05)

        # After the tool call, the model returns a SHORT final response that
        # does NOT start with the pre-tool prefix.  The continuation calculator
        # would return empty (no prefix match → full text returned, but if the
        # streaming edit already showed pre_tool_text, the prefix-based logic
        # wrongly matches).  Simulate this by setting _last_sent_text to the
        # pre-tool content, then finishing with different post-tool content.
        consumer._last_sent_text = pre_tool_text
        post_tool_response = "⏰ Script timed out after 30s and was killed."
        consumer.finish()
        await task

        # The fallback should send the post-tool response via
        # _send_fallback_final.
        await consumer._send_fallback_final(post_tool_response)

        # Verify the final text was sent (not silently dropped)
        sent = False
        for call in adapter.send.call_args_list:
            content = call[1].get("content", call[0][0] if call[0] else "")
            if "timed out" in str(content):
                sent = True
                break
        assert sent, (
            "Post-tool timeout response was silently dropped by "
            "_send_fallback_final — the #10807 fix should prevent this"
        )

    @pytest.mark.asyncio
    async def test_fallback_final_deletes_partial_after_full_resend(self):
        """After fallback re-sends the COMPLETE response, the frozen partial
        must be deleted so the user sees only the complete response (#16668).
        Full resend happens when the visible prefix doesn't match the final
        text (e.g. post-segment-break content, #10807)."""
        adapter = MagicMock()
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_new"),
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True),
        )
        adapter.delete_message = AsyncMock(return_value=None)
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # The stale partial shows pre-tool text that is NOT a prefix of the
        # final response — fallback re-sends the complete final text.
        consumer._message_id = "msg_partial"
        consumer._last_sent_text = "Let me check that for you…"

        await consumer._send_fallback_final("Working on it. Done!")

        adapter.delete_message.assert_awaited_once_with("chat_123", "msg_partial")
        assert consumer._final_response_sent is True

    @pytest.mark.asyncio
    async def test_fallback_final_keeps_partial_after_tail_only_send(self):
        """When the fallback sends only the missing TAIL (visible prefix
        matches the final text), the partial message IS the head of the
        answer — deleting it would leave the user with only the last part
        of the response (the 'model sent only the second half' bug)."""
        adapter = MagicMock()
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_new"),
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True),
        )
        adapter.delete_message = AsyncMock(return_value=None)
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Visible partial is a true prefix of the final response — the
        # fallback dedup sends only the tail.
        consumer._message_id = "msg_partial"
        consumer._last_sent_text = "Working on i"

        await consumer._send_fallback_final("Working on it. Done!")

        # Tail was sent...
        sent_contents = [
            c.kwargs.get("content", "") for c in adapter.send.call_args_list
        ]
        assert any("Done!" in s and "Working on i" not in s for s in sent_contents)
        # ...and the head-bearing partial was NOT deleted.
        adapter.delete_message.assert_not_awaited()
        assert consumer._final_response_sent is True


class TestFinalResponseDeliveryGuard:
    """Regression coverage for #10748 — _final_response_sent must reflect
    actual delivery of the *current* chunked send, not the cumulative
    `_already_sent` flag (which earlier tool-progress edits or fallback-mode
    promotion can taint)."""

    @pytest.mark.asyncio
    async def test_split_overflow_failed_send_does_not_mark_final_sent(self):
        """Split-overflow path: if every chunk send fails on done frame,
        _final_response_sent must stay False so the gateway falls back."""
        adapter = MagicMock()
        # Every send fails — _send_new_chunk returns the passed-in reply_to.
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=False, error="network down"),
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True),
        )
        adapter.MAX_MESSAGE_LENGTH = 100
        adapter.truncate_message = MagicMock(
            side_effect=lambda text, limit: [text[:limit], text[limit:]],
        )

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Simulate prior tool-progress edits that set _already_sent
        consumer._already_sent = True

        # Long text > MAX_MESSAGE_LENGTH, no existing message id (fresh send path)
        long_text = "x" * 200
        consumer.on_delta(long_text)
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.05)
        consumer.finish()
        await task

        assert consumer._final_response_sent is False, (
            "_already_sent leaked into _final_response_sent — gateway will "
            "wrongly suppress its fallback delivery (#10748)"
        )

    @pytest.mark.asyncio
    async def test_failed_head_send_yields_the_loop_instead_of_spinning(self):
        """While the overflowing buffer waits for the fallback final after a head send failed,
        the run loop must still sleep between passes: the buffer stays over the debounce
        threshold, so re-entering the split on every pass without a yield starves every other
        task on the loop (WS fan-out, timers) for the rest of the turn."""
        adapter = MagicMock()

        async def failing_send(**_kw):
            await asyncio.sleep(0)  # a real transport yields; without it the test could only hang
            return SimpleNamespace(success=False, error="network down")

        adapter.send = AsyncMock(side_effect=failing_send)
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
        adapter.MAX_MESSAGE_LENGTH = 100
        adapter.truncate_message = MagicMock(side_effect=lambda text, limit: [text[:limit], text[limit:]])

        consumer = GatewayStreamConsumer(adapter, "chat_123", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5))
        consumer.on_delta("x" * 1200)  # past the 500-codepoint floor of the safe limit
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.3)  # health: allow HX013 -- the window is the measurement: passes per 0.3s tell a yielding loop from a spinning one
        passes = adapter.send.await_count
        consumer.finish()
        await task

        # ~6 loop passes fit in 0.3s at the 50ms cadence; a spinning loop makes thousands.
        assert passes < 50, f"stream consumer spun {passes} head-send attempts in 0.3s without yielding"


    @pytest.mark.asyncio
    async def test_failed_first_send_leaves_no_uneditable_partial_preview(self):
        """A failed first send disables edits: a preview sent after it could never be updated and
        would stay on screen truncated next to the final. Only the complete reply reaches the chat."""
        delivered = []
        results = iter([SimpleNamespace(success=False, error="timeout", retryable=True)])

        async def send(**kw):
            result = next(results, None) or SimpleNamespace(success=True, message_id=f"m{len(delivered) + 1}")
            if result.success:
                delivered.append(kw["content"])
            return result

        adapter = MagicMock()
        adapter.send = AsyncMock(side_effect=send)
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
        adapter.MAX_MESSAGE_LENGTH = 4096
        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor="")
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        consumer.on_delta("preview never landed ")
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.08)
        consumer.on_delta("and more streamed text ")
        await asyncio.sleep(0.08)
        consumer.on_delta("then the end.")
        consumer.finish()
        await asyncio.wait_for(task, timeout=10)

        assert delivered == ["preview never landed and more streamed text then the end."]


class TestFinalContentDeliveredGuard:
    """Regression coverage for #25010 — _final_content_delivered must only be
    set when the final response is actually confirmed delivered to the user,
    not when a mid-stream edit happened to show partial content.  Prematurely
    setting this flag causes the gateway to suppress the normal final send,
    leaving the user with an incomplete partial message."""

    @pytest.mark.asyncio
    async def test_mid_stream_edit_success_does_not_mark_content_delivered(self):
        """When the mid-stream edit with finalize=True succeeds but the
        subsequent finalize edit fails, _final_content_delivered must stay
        False so the gateway does not suppress its fallback send (#25010).

        Simulates TelegramAdapter which sets REQUIRES_EDIT_FINALIZE=True,
        requiring a second finalize edit even when content is unchanged."""
        adapter = MagicMock()
        adapter.REQUIRES_EDIT_FINALIZE = True  # Telegram adapter behavior
        # First send (initial streaming message) succeeds.
        # Mid-stream edit succeeds.
        # Final finalize edit fails, and the consumer's own fallback send also
        # fails, so no path has confirmed the complete final response reached
        # the user.
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=False))
        adapter.send = AsyncMock(side_effect=[
            SimpleNamespace(success=True, message_id="msg_1"),
            SimpleNamespace(success=False, error="network down"),
        ])
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Simulate streaming: send initial text, then more text, then done
        consumer.on_delta("Part one of the response...\n")
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.05)
        # Keep the second delta buffered until finish so the complete answer is
        # not already visible before the final edit attempt fails.
        consumer.cfg.buffer_threshold = 10_000
        consumer._current_edit_interval = 10.0

        consumer.on_delta("Part two, the complete final answer.\n")
        await asyncio.sleep(0.05)

        consumer.finish()
        await task

        # The key assertion: _final_content_delivered must NOT be True,
        # because the final edit failed and the complete response was never
        # confirmed delivered.
        assert consumer._final_content_delivered is False, (
            "_final_content_delivered was prematurely set to True — gateway "
            "will wrongly suppress its fallback send, leaving the user with "
            "an incomplete partial message (#25010)"
        )
        # The gateway must still be allowed to send the complete response
        assert consumer._final_response_sent is False, (
            "_final_response_sent must also be False when the final edit failed"
        )


    @pytest.mark.asyncio
    async def test_fallback_partial_send_does_not_mark_final_sent(self):
        """When fallback final send delivers only some chunks before failing,
        _final_response_sent must stay False so the gateway can still attempt
        a complete final send (#25010)."""
        call_count = 0

        async def fake_send(*, chat_id, content, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                return SimpleNamespace(success=True, message_id="msg_1")
            # Third chunk (fallback continuation) FAILS
            return SimpleNamespace(success=False, error="flood_control:13.0")

        adapter = MagicMock()
        adapter.send = AsyncMock(side_effect=fake_send)
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=False, error="flood_control:13.0"),
        )
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Trigger enough delta to enter fallback mode
        consumer.on_delta("Initial streaming text...\n")
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.05)

        # Send a very long text that will trigger overflow/fallback
        long_text = ("x" * 3000 + "\n") + ("y" * 3000 + "\n") + "Final answer.\n"
        consumer.on_delta(long_text)
        await asyncio.sleep(0.1)

        consumer.finish()
        await task

        assert consumer._final_response_sent is False, (
            "Partial fallback send must not set _final_response_sent — gateway "
            "must still be able to deliver the complete response (#25010)"
        )


class TestInitialOverflowRollingEdit:

    @pytest.mark.asyncio
    async def test_initial_overflow_uses_adapter_fence_aware_split(self):
        """Initial rolling sends must preserve the adapter's fence contract."""
        adapter = TestUtf16OverflowDetection()._make_telegram_like_adapter()
        from gateway.platforms.base import utf16_len

        msg_ids = iter(["msg_1", "msg_2", "msg_3"])
        adapter.send = AsyncMock(
            side_effect=lambda **kw: SimpleNamespace(
                success=True,
                message_id=next(msg_ids),
            )
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_3"),
        )
        raw_limit = 700
        adapter.MAX_MESSAGE_LENGTH = raw_limit
        splitter = MagicMock(side_effect=adapter.truncate_message)
        adapter.truncate_message = splitter

        config = StreamConsumerConfig(
            edit_interval=0.01,
            buffer_threshold=5,
            cursor=" ▉",
        )
        consumer = GatewayStreamConsumer(adapter, "chat_fenced", config)
        fenced = "```python\n" + ("print('x')\n" * 100) + "```"
        safe_limit = raw_limit - utf16_len(config.cursor) - 100
        expected_chunks = adapter.truncate_message(
            fenced, safe_limit, len_fn=adapter.message_len_fn,
        )
        splitter.reset_mock()

        consumer.on_delta(fenced)
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.08)
        consumer.on_delta("\nTail after the fenced stream.")
        await asyncio.sleep(0.08)
        consumer.finish()
        await task

        sent_texts = [call.kwargs["content"] for call in adapter.send.call_args_list]
        edited_texts = [call.kwargs["content"] for call in adapter.edit_message.call_args_list]
        assert splitter.call_count >= 1
        assert all(text.count("```") % 2 == 0 for text in sent_texts + edited_texts)
        assert len(sent_texts) == len(expected_chunks)
        assert sent_texts[:-1] == expected_chunks[:-1]
        # The tail is the live preview later deltas extend: it drops the " (n/n)" indicator, which
        # would otherwise end up embedded mid-reply ("``` (2/2)\nTail after ...").
        indicator = f" ({len(expected_chunks)}/{len(expected_chunks)})"
        assert expected_chunks[-1].endswith(indicator)
        assert sent_texts[-1].startswith(expected_chunks[-1][: -len(indicator)])
        assert not any(indicator in text for text in edited_texts)
        assert any("Tail after the fenced stream." in text for text in edited_texts)
        assert all(utf16_len(text) <= safe_limit for text in sent_texts)


class TestEditOverflowSplitAndDeliver:
    """When edit_message split-and-delivers an oversized payload across the
    original message + N continuations (Telegram >4096 UTF-16), the consumer
    must update _message_id to the latest continuation, reset _last_sent_text,
    and fire on_new_message so subsequent tool-progress bubbles linearize
    below the new visible message."""

    @pytest.mark.asyncio
    async def test_consumer_advances_message_id_on_split_and_deliver(self):
        adapter = MagicMock()
        # Simulate edit_message split-and-deliver: success=True with the
        # final continuation's id and a populated continuation_message_ids
        # tuple (the new SendResult contract).
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(
            success=True,
            message_id="msg_continuation_2",
            continuation_message_ids=("msg_continuation_1", "msg_continuation_2"),
        ))
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_initial"),
        )
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(
            edit_interval=0.01, buffer_threshold=5, cursor="",
        )
        consumer = GatewayStreamConsumer(adapter, "chat_999", config)

        # Track on_new_message firings.
        new_msg_count = [0]
        consumer._on_new_message = lambda: new_msg_count.__setitem__(0, new_msg_count[0] + 1)

        # Seed the consumer as if a first send succeeded already.
        consumer._message_id = "msg_initial"
        consumer._last_sent_text = "old"
        consumer._already_sent = True

        # Drive an edit that the adapter "split and delivers".
        ok = await consumer._send_or_edit("new full text after overflow")

        assert ok is True
        # Consumer advanced to the latest continuation id.
        assert consumer._message_id == "msg_continuation_2"
        # Skip-if-same cache reset so the next edit doesn't false-positive.
        assert consumer._last_sent_text == ""
        # on_new_message fired so the tool-progress bubble breaks below
        # the new continuation (per the openclaw #32535 lesson).
        assert new_msg_count[0] == 1


class TestInterimCommentaryMessages:
    @pytest.mark.asyncio
    async def test_commentary_message_stays_separate_from_final_stream(self):
        adapter = MagicMock()
        adapter.send = AsyncMock(side_effect=[
            SimpleNamespace(success=True, message_id="msg_1"),
            SimpleNamespace(success=True, message_id="msg_2"),
        ])
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
        adapter.MAX_MESSAGE_LENGTH = 4096

        consumer = GatewayStreamConsumer(
            adapter,
            "chat_123",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5),
        )

        consumer.on_commentary("I'll inspect the repository first.")
        consumer.on_delta("Done.")
        consumer.finish()

        await consumer.run()

        sent_texts = [call[1]["content"] for call in adapter.send.call_args_list]
        assert sent_texts == ["I'll inspect the repository first.", "Done."]
        assert consumer.final_response_sent is True


class TestCancelledConsumerSetsFlags:
    """Cancellation must set final_response_sent when already_sent is True.

    The 5-second stream_task timeout in gateway/run.py can cancel the
    consumer while it's still processing.  If final_response_sent stays
    False, the gateway falls through to the normal send path and the
    user sees a duplicate message.
    """

    @pytest.mark.asyncio
    async def test_cancelled_with_already_sent_marks_final_response_sent(self):
        """Cancelling after content was sent should set final_response_sent."""
        adapter = MagicMock()
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_1")
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True)
        )
        adapter.MAX_MESSAGE_LENGTH = 4096

        consumer = GatewayStreamConsumer(
            adapter,
            "chat_123",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5),
        )

        # Stream some text — the consumer sends it and sets already_sent
        consumer.on_delta("Hello world")
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.08)

        assert consumer.already_sent is True

        # Cancel the task (simulates the 5-second timeout in gateway)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        # The fix: final_response_sent should be True even though _DONE
        # was never processed, preventing a duplicate message.
        assert consumer.final_response_sent is True


# ── Think-block filtering unit tests ─────────────────────────────────────


def _make_consumer() -> GatewayStreamConsumer:
    """Create a bare consumer for unit-testing the filter (no adapter needed)."""
    adapter = MagicMock()
    return GatewayStreamConsumer(adapter, "chat_test")


class TestFilterAndAccumulate:
    """Unit tests for _filter_and_accumulate think-block suppression."""

    def test_opening_tag_split_across_deltas(self):
        c = _make_consumer()
        c._filter_and_accumulate("<thi")
        # Partial tag held back
        assert c._accumulated == ""
        c._filter_and_accumulate("nk>hidden</think>shown")
        assert c._accumulated == "shown"

    @pytest.mark.parametrize(
        "tag",
        ["ThInK", "REASONING"],
    )
    def test_reasoning_tags_are_case_insensitive(self, tag):
        c = _make_consumer()
        c._filter_and_accumulate(f"<{tag}>hidden reasoning</{tag}>Visible answer")
        assert c._accumulated == "Visible answer"
        assert "hidden reasoning" not in c._accumulated


    @pytest.mark.parametrize("name", THINK_TAG_NAMES)
    def test_every_scrubber_tag_is_filtered_when_streamed(self, name):
        """A tag added to the shared list is automatically hidden by the gateway stream filter."""
        c = _make_consumer()
        for chunk in (f"<{name}>", "hidden", f"</{name}>", "visible"):
            c._filter_and_accumulate(chunk)
        c._flush_think_buffer()
        assert c._accumulated == "visible"

    def test_prose_mention_not_stripped(self):
        """<think> mentioned mid-line in prose should NOT trigger filtering."""
        c = _make_consumer()
        c._filter_and_accumulate("The <think> tag is used for reasoning")
        assert "<think>" in c._accumulated
        assert "used for reasoning" in c._accumulated


    def test_think_with_only_whitespace_before(self):
        """<think> preceded by only whitespace on its line is a boundary."""
        c = _make_consumer()
        c._filter_and_accumulate("  <think>hidden</think>visible")
        # Leading whitespace before the tag is emitted, then block is stripped
        assert c._accumulated == "  visible"

    def test_flush_think_buffer_on_non_tag(self):
        """Partial tag that turns out not to be a tag is flushed."""
        c = _make_consumer()
        c._filter_and_accumulate("<thi")
        assert c._accumulated == ""
        # Flush explicitly (simulates stream end)
        c._flush_think_buffer()
        assert c._accumulated == "<thi"


class TestFilterAndAccumulateIntegration:
    """Integration: verify think blocks don't leak through the full run() path."""

    @pytest.mark.asyncio
    async def test_think_block_not_sent_to_platform(self):
        """Think blocks should be filtered before platform edit."""
        adapter = MagicMock()
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_1")
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True)
        )
        adapter.MAX_MESSAGE_LENGTH = 4096

        consumer = GatewayStreamConsumer(
            adapter,
            "chat_test",
            StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5),
        )

        # Simulate streaming: think block then visible text
        consumer.on_delta("<think>deep reasoning here</think>")
        consumer.on_delta("The answer is 42.")
        consumer.finish()

        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.15)

        # The final text sent to the platform should NOT contain <think>
        all_calls = list(adapter.send.call_args_list) + list(
            adapter.edit_message.call_args_list
        )
        for call in all_calls:
            args, kwargs = call
            content = kwargs.get("content") or (args[0] if args else "")
            assert "<think>" not in content, f"Think tag leaked: {content}"
            assert "deep reasoning" not in content

        try:
            task.cancel()
            await task
        except asyncio.CancelledError:
            pass


# ── buffer_only mode tests ─────────────────────────────────────────────


class TestBufferOnlyMode:
    """Verify buffer_only mode suppresses intermediate edits and only
    flushes on structural boundaries (done, segment break, commentary)."""


    @pytest.mark.asyncio
    async def test_flushes_on_segment_break(self):
        """A segment break (tool call boundary) flushes accumulated text."""
        adapter = MagicMock()
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.send = AsyncMock(side_effect=[
            SimpleNamespace(success=True, message_id="msg1"),
            SimpleNamespace(success=True, message_id="msg2"),
        ])
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))

        cfg = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor="", buffer_only=True)
        consumer = GatewayStreamConsumer(adapter, "!room:server", config=cfg)

        consumer.on_delta("Before tool call")
        consumer.on_delta(None)
        consumer.on_delta("After tool call")
        consumer.finish()

        await consumer.run()

        assert adapter.send.call_count == 2
        assert "Before tool call" in adapter.send.call_args_list[0][1]["content"]
        assert "After tool call" in adapter.send.call_args_list[1][1]["content"]
        adapter.edit_message.assert_not_called()


# ── Cursor stripping on fallback (#7183) ────────────────────────────────────


class TestCursorStrippingOnFallback:
    """Regression: cursor must be stripped when fallback continuation is empty (#7183).

    When _send_fallback_final is called with nothing new to deliver (the visible
    partial already matches final_text), the last edit may still show the cursor
    character because fallback mode was entered after a failed edit.  Before the
    fix this would leave the message permanently frozen with a visible ▉.
    """

    @pytest.mark.asyncio
    async def test_cursor_stripped_when_continuation_empty(self):
        """_send_fallback_final must attempt a final edit to strip the cursor."""
        adapter = MagicMock()
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg-1")
        )

        consumer = GatewayStreamConsumer(
            adapter, "chat-1",
            config=StreamConsumerConfig(cursor=" ▉"),
        )
        consumer._message_id = "msg-1"
        consumer._last_sent_text = "Hello world ▉"
        consumer._fallback_final_send = False

        await consumer._send_fallback_final("Hello world")

        adapter.edit_message.assert_called_once()
        call_args = adapter.edit_message.call_args
        assert call_args.kwargs["content"] == "Hello world"
        assert consumer._already_sent is True
        # _last_sent_text should reflect the cleaned text after a successful strip
        assert consumer._last_sent_text == "Hello world"


# ── on_new_message callback (tool-progress linearization) ─────────────


class TestOnNewMessageCallback:
    """The on_new_message callback fires whenever a fresh content bubble
    lands on the platform. Gateway uses this to close off the current
    tool-progress bubble so the next tool.started opens a new bubble
    below the content — preserving chronological order in the chat.

    Before this callback existed (post PR #7885), content messages got
    their own bubbles after segment breaks, but the tool-progress task
    kept editing the ORIGINAL progress bubble above all new content.
    Result: tool lines appeared stacked in the upper bubble while
    content messages lined up below, making the timeline look scrambled.
    """


    @pytest.mark.asyncio
    async def test_callback_fires_once_per_segment(self):
        """A new first-send fires the callback again after segment break."""
        adapter = MagicMock()
        msg_counter = iter(["msg_1", "msg_2", "msg_3"])
        adapter.send = AsyncMock(
            side_effect=lambda **kw: SimpleNamespace(success=True, message_id=next(msg_counter))
        )
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
        adapter.MAX_MESSAGE_LENGTH = 4096

        events = []
        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1)
        consumer = GatewayStreamConsumer(
            adapter, "chat", config,
            on_new_message=lambda: events.append("reset"),
        )

        consumer.on_delta("First preamble")
        consumer.on_delta(None)
        consumer.on_delta("Second preamble")
        consumer.on_delta(None)
        consumer.on_delta("Final answer")
        consumer.finish()
        await consumer.run()

        # Three content bubbles ⇒ three reset notifications. (Segment text
        # must clear the sub-floor standalone-message guard — a 1-2 token
        # preamble is intentionally held back now, see #99026.)
        assert events == ["reset", "reset", "reset"]




class TestUtf16OverflowDetection:
    """Regression coverage for #11170 — Telegram counts message length in
    UTF-16 code units, not Python codepoints. A response with supplementary
    characters (emoji, CJK in some ranges) can have len()=3000 codepoints
    but utf16_len()=5000+ units, blowing past Telegram's 4096 limit."""

    def _make_telegram_like_adapter(self):
        """Construct a minimal BasePlatformAdapter subclass that overrides
        message_len_fn like Telegram does."""
        from gateway.platforms.base import utf16_len, BasePlatformAdapter

        TelegramLikeAdapter = type(
            "TelegramLikeAdapter",
            (BasePlatformAdapter,),
            {
                "MAX_MESSAGE_LENGTH": 4096,
                "message_len_fn": property(lambda self: utf16_len),
            },
        )
        # Defeat ABCMeta abstract-instantiation guard by clearing the cached
        # abstract methods set after class creation.
        TelegramLikeAdapter.__abstractmethods__ = frozenset()
        adapter = TelegramLikeAdapter.__new__(TelegramLikeAdapter)
        adapter._typing_paused = set()
        adapter._fatal_error_message = None
        return adapter

    @pytest.mark.asyncio
    async def test_emoji_text_exceeding_utf16_limit_triggers_overflow_split(self):
        """A response that is under 4096 codepoints but over 4096 UTF-16
        units must trigger the overflow-split path."""
        from gateway.platforms.base import utf16_len

        adapter = self._make_telegram_like_adapter()
        # Mock the send/edit methods we actually call
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="msg_1"),
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True),
        )
        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # 🚀 is 1 codepoint = 2 UTF-16 units. 2200 of them = 2200 codepoints,
        # 4400 UTF-16 units. Under the codepoint-equivalent limit (would not
        # trigger split with len()) but over Telegram's UTF-16 4096 limit.
        emoji_text = "🚀" * 2200
        assert len(emoji_text) < adapter.MAX_MESSAGE_LENGTH, (
            "Test setup invariant: codepoint count under limit"
        )
        assert utf16_len(emoji_text) > adapter.MAX_MESSAGE_LENGTH, (
            "Test setup invariant: UTF-16 count over limit"
        )

        consumer.on_delta(emoji_text)
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.05)
        consumer.finish()
        await task

        # The fix: stream consumer detects UTF-16 overflow using the adapter's
        # length function.  Without that, len() would return 2200 (under the
        # limit) and Hermes would attempt a single over-limit Telegram send.
        sent_texts = [call.kwargs["content"] for call in adapter.send.call_args_list]
        assert len(sent_texts) == 2, (
            "UTF-16 overflow not detected — emoji text bypassed split path"
        )
        max_units = 4096
        assert all(utf16_len(text) <= max_units for text in sent_texts), (
            f"split chunks still exceed Telegram UTF-16 limit: "
            f"{[utf16_len(text) for text in sent_texts]}"
        )


class TestFreshFinalRespectsAdapterDecline:
    """Regression: when an adapter explicitly declines fresh-final via
    ``prefers_fresh_final_streaming = False``, the time-based
    ``_should_send_fresh_final()`` must NOT override that decision.
    (#47048 — Telegram rich-message overlap with legacy MarkdownV2 preview)
    """

    @pytest.mark.asyncio
    async def test_adapter_decline_fresh_final_overrides_time_threshold(self):
        """Adapter with prefers_fresh_final_streaming=False must NOT take
        the fresh-final path even when fresh_final_after_seconds is large."""
        adapter = MagicMock()
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.send = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="rich_msg"),
        )
        adapter.edit_message = AsyncMock(
            return_value=SimpleNamespace(success=True, message_id="edit_msg"),
        )
        adapter.delete_message = AsyncMock(return_value=True)
        # Adapter explicitly declines fresh-final (like Telegram)
        adapter.prefers_fresh_final_streaming = MagicMock(return_value=False)

        config = StreamConsumerConfig(
            edit_interval=0.01,
            buffer_threshold=5,
            fresh_final_after_seconds=1.0,  # time threshold would trigger
            cursor=" ▉",
        )
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Simulate: first message sent during streaming
        consumer.on_delta("Hello world")
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0.05)
        # First message should have been sent
        assert consumer._message_id is not None
        # Simulate time passing (beyond threshold)
        consumer._message_created_ts -= 10.0

        # Finalize
        consumer.on_delta("Hello world final")
        consumer.finish()
        await task

        # The adapter declined fresh-final, so send() should NOT have been
        # called for the final message — only edit_message(finalize=True).
        adapter.send.assert_called_once()  # Only the initial send
        adapter.edit_message.assert_called()  # Finalize edit
        # Verify edit was called with finalize=True
        edit_calls = [
            c for c in adapter.edit_message.call_args_list
            if c.kwargs.get("finalize") or (len(c.args) > 3 and c.args[3])
        ]
        assert len(edit_calls) >= 1, (
            "Expected finalize=True edit call, got none"
        )


# ── run_still_current staleness guard ────────────────────────────────────

class TestRunStillCurrentGuard:
    """Verify that the stream consumer abandons delivery when the session is
    reset (e.g. /new or /stop), preventing stale deltas from reaching the user."""


    @pytest.mark.asyncio
    async def test_abandons_stream_after_one_edit_when_session_reset(self):
        """If staleness flips after the first edit, the consumer stops
        on the next loop iteration and does not send the final response."""
        adapter = MagicMock()
        send_result = SimpleNamespace(success=True, message_id="msg_1")
        adapter.send = AsyncMock(return_value=send_result)
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
        adapter.MAX_MESSAGE_LENGTH = 4096

        call_count = [0]

        def is_current():
            call_count[0] += 1
            return call_count[0] == 1

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=3)
        consumer = GatewayStreamConsumer(
            adapter, "chat_123", config,
            run_still_current=is_current,
        )

        consumer.on_delta("First segment")
        consumer.on_delta(None)  # segment break → resets message_id
        consumer.on_delta("Second segment text that will be stale")
        # No finish() — staleness should prevent second segment from sending

        await consumer.run()

        # First segment was sent, second was abandoned
        assert adapter.send.call_count == 1
        assert "First segment" in adapter.send.call_args_list[0][1]["content"]
        assert consumer._final_response_sent is False


# ── _strip_orphan_close_tags regression tests ──────────────────────────
# Regression guard for the /think tag leak: when the stream consumer is
# NOT inside a think block, stray close tags like </think> must be
# stripped before text is accumulated — otherwise they leak to Telegram.
# (Reported by Tony on 2026-06-09.)


class TestStripOrphanCloseTags:
    """Verify orphan close tags are stripped from text the stream consumer
    would accumulate while NOT inside a think block."""

    @pytest.mark.parametrize(
        "tag",
        [
            "</think>",
            "</THINKING>",
        ],
    )
    def test_all_close_tag_variants_stripped(self, tag):
        text = f"before{tag}after"
        result = GatewayStreamConsumer._strip_orphan_close_tags(text)
        assert tag not in result
        assert "before" in result and "after" in result


class TestConfirmedFinalDeliveryConsultsCommentaryRecord:
    """The gateway's final-send predicate must recognise a final reply the consumer already
    delivered through the commentary path even when the runtime never set ``response_previewed``
    (codex app-server final agentMessage, #74248 / #80519) — and must still send a distinct final.
    Only DURABLE deliveries count: a draft frame followed by a failed finalize send must leave the
    fallback final send armed (#51828 / #33793 failed-finalize family)."""

    @staticmethod
    def _consumer_after_commentary(text):
        adapter = MagicMock()
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="m1"))
        c = GatewayStreamConsumer(adapter=adapter, chat_id="c1")
        assert asyncio.run(c._send_commentary(text)) is True
        return c

    @staticmethod
    def _mark_streamed_delivery(consumer, final_text):
        """Drive the production gateway boundary that decides ``already_sent`` for the normal final send."""
        from gateway.run_turn import GatewayTurnMixin
        response = {"final_response": final_text}
        turn_ctx = SimpleNamespace(
            stream_consumer_holder=[consumer], source=SimpleNamespace(platform="telegram"), session_key="s1",
        )
        asyncio.run(GatewayTurnMixin()._run_agent_mark_streamed_delivery(response, turn_ctx))
        return response

    def test_same_text_delivered_as_commentary_suppresses_normal_final_send_without_previewed_flag(self):
        c = self._consumer_after_commentary("Native compaction is active.")
        response = self._mark_streamed_delivery(c, "Native compaction is active.")
        assert response.get("already_sent") is True

    def test_distinct_final_after_commentary_is_still_sent(self):
        from gateway.run_turn import GatewayTurnMixin
        c = self._consumer_after_commentary("Checking the compaction config first.")
        assert GatewayTurnMixin._run_agent_stream_confirmed_final_delivery(
            c, "Native compaction is active.", previewed=False) is False

    def test_draft_streamed_text_with_failed_finalize_send_keeps_fallback_final_send(self):
        """Drafts set ``_last_sent_text`` but are ephemeral: when the finalize send then fails
        (429/flood), the reply is NOT on screen — ``already_sent`` must stay unset so the gateway's
        fallback final send fires instead of silently losing the reply."""
        adapter = MagicMock()
        adapter.send_draft = AsyncMock(return_value=SimpleNamespace(success=True))
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=False, message_id=None, error="429"))
        c = GatewayStreamConsumer(adapter=adapter, chat_id="c1")
        c._use_draft_streaming, c._draft_id = True, "d1"
        text = "Native compaction is active."

        async def stream_then_finalize():
            assert await c._send_or_edit(text, finalize=False) is True
            assert await c._send_or_edit(text, finalize=True) is False

        asyncio.run(stream_then_finalize())
        assert adapter.send_draft.await_count == 1 and adapter.send.await_count >= 1
        assert c.already_sent is False and c.final_response_sent is False
        assert c.has_delivered_text(text) is True  # draft-only visibility, not durable
        response = self._mark_streamed_delivery(c, text)
        assert not response.get("already_sent")


class TestHasDeliveredTextAfterSegmentBreak:
    """has_delivered_text must find a delivered segment after a segment break,
    but must not claim text from a failed delivery. (#65919 review)"""

    def test_finds_delivered_segment_after_segment_break(self):
        """A successfully delivered segment must still be found by
        has_delivered_text after _reset_segment_state runs."""
        c = _make_consumer()
        # Simulate a successfully delivered segment
        c._last_sent_text = "Here is the first segment"
        c._reset_segment_state()
        # After the reset, has_delivered_text must still find it
        assert c.has_delivered_text("Here is the first segment") is True


# ── Flush barrier (clarify-ordering) tests ───────────────────────────────


class TestFlushPendingSync:
    """flush_pending_sync() is the ordering barrier that guarantees buffered
    prose lands on the platform BEFORE a blocking interactive prompt (clarify
    poll) is sent. Regression coverage for the bug where the poll raced ahead
    of its own explanation, rendering the question above the prose.
    """

    @pytest.mark.asyncio
    async def test_flush_delivers_buffered_commentary_before_returning(self):
        """A commentary message queued before the flush barrier must be sent
        to the adapter before flush_pending_sync() returns True."""
        adapter = MagicMock()
        sent_order = []

        async def _send(*args, **kwargs):
            sent_order.append(("send", kwargs.get("content", "")))
            return SimpleNamespace(success=True, message_id="msg_1")

        async def _edit(*args, **kwargs):
            sent_order.append(("edit", kwargs.get("content", "")))
            return SimpleNamespace(success=True)

        adapter.send = AsyncMock(side_effect=_send)
        adapter.edit_message = AsyncMock(side_effect=_edit)
        adapter.MAX_MESSAGE_LENGTH = 4096

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Mirror the live config that exhibits the bug: streaming off but
        # interim assistant messages on, so prose arrives as commentary.
        consumer.on_commentary("Now I get the full picture. Here's the situation.")

        # Run the drain loop concurrently while we block on the flush barrier
        # from a worker thread (mirrors the agent thread calling the clarify
        # callback while the consumer task drains on the event loop).
        task = asyncio.create_task(consumer.run())
        flushed = await asyncio.to_thread(consumer.flush_pending_sync, 3.0)

        assert flushed is True, "flush_pending_sync should complete within timeout"
        # The commentary must already be on screen by the time flush returns.
        assert any(
            "full picture" in content for _kind, content in sent_order
        ), f"Commentary not delivered before flush returned: {sent_order!r}"

        consumer.finish()
        await task


    @pytest.mark.asyncio
    async def test_flush_completes_on_oversized_buffered_prose(self):
        """Regression: oversized prose takes the overflow-split `continue`
        path in run(), which previously skipped the flush-event set, stalling
        the caller for the full timeout. The flush must still complete promptly
        and the prose must be delivered before it returns."""
        adapter = MagicMock()
        sent = []

        async def _send(*args, **kwargs):
            sent.append(kwargs.get("content", ""))
            return SimpleNamespace(success=True, message_id=f"m{len(sent)}")

        adapter.send = AsyncMock(side_effect=_send)
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
        adapter.MAX_MESSAGE_LENGTH = 4096
        # Real splitter so the overflow branch (message_id is None +
        # len > safe_limit) is actually taken.
        adapter.truncate_message = (
            lambda text, limit, len_fn=len: [
                text[i:i + limit] for i in range(0, len(text), limit)
            ]
        )

        config = StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5)
        consumer = GatewayStreamConsumer(adapter, "chat_123", config)

        # Commentary far larger than the platform limit → overflow split path.
        big = "X" * 9000
        consumer.on_commentary(big)

        task = asyncio.create_task(consumer.run())
        # Tight timeout: if the continue-path skips the set, this returns False.
        flushed = await asyncio.to_thread(consumer.flush_pending_sync, 2.0)

        assert flushed is True, (
            "flush stalled — overflow `continue` path did not signal the barrier"
        )
        assert sent, "oversized prose was not delivered before flush returned"
        assert sum(len(c) for c in sent) >= 9000

        consumer.finish()
        await task



@pytest.mark.asyncio
@pytest.mark.parametrize("before_finish", [(), ("a", None)], ids=["finish", "delta_segment_finish"])
async def test_finish_from_the_agent_thread_ends_the_run_without_waiting_out_a_poll_tick(
        monkeypatch, before_finish):
    """The turn's cleanup awaits this task before the authority publishes ``message.complete``, so
    ``finish()`` from the agent's thread must end the run at once, not at the drain loop's next
    poll tick (up to 50 ms on every turn). The tick is stretched to 30 s: only the wake can end it.
    A segment break queued ahead of ``_DONE`` stops the woken drain early; ``_DONE`` must not then
    wait out a fresh tick."""
    import threading
    import time

    from gateway import stream_consumer

    real_sleep, real_timeout = asyncio.sleep, asyncio.timeout
    ticking = threading.Event()  # the drain loop has entered its poll tick

    async def long_sleep(delay, *args, **kwargs):  # a tick that sleeps it out
        if delay == 0.05:
            ticking.set()
            delay = 30
        return await real_sleep(delay, *args, **kwargs)

    def long_timeout(delay):  # a tick that waits for the wake under a timeout
        if delay == 0.05:
            ticking.set()
            delay = 30
        return real_timeout(delay)

    monkeypatch.setattr(stream_consumer.asyncio, "sleep", long_sleep)
    monkeypatch.setattr(stream_consumer.asyncio, "timeout", long_timeout)
    holder = {}

    def agent_thread():  # as the agent thread does, once the loop is already in its tick
        assert ticking.wait(5)
        for delta in before_finish:
            holder["consumer"].on_delta(delta)
        holder["consumer"].finish()

    async def send(**_kw):
        if not holder.get("finishing"):
            holder["finishing"] = True
            threading.Thread(target=agent_thread).start()
        return SimpleNamespace(success=True, message_id="m1")

    adapter = MagicMock()
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.send = AsyncMock(side_effect=send)
    adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True, message_id="m1"))
    consumer = holder["consumer"] = GatewayStreamConsumer(
        adapter, "chat", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""))
    consumer.on_delta("Hello there.")
    started = time.monotonic()
    await asyncio.wait_for(consumer.run(), timeout=5)  # the consumer absorbs a timeout's cancel: time it
    adapter.send.assert_awaited()
    assert time.monotonic() - started < 2.5


def test_a_consumed_finish_wake_never_spins_a_loop_that_keeps_polling():
    """A drain that cannot end on ``_DONE`` (an oversized whitespace-only buffered reply loses it to the
    overflow retry) keeps polling: the woken tick must still sleep between polls, never busy-spin the
    gateway's event loop (other coroutines keep running)."""
    import threading

    progress = []

    async def scenario():
        adapter = MagicMock()
        adapter.REQUIRES_EDIT_FINALIZE = False
        adapter.MAX_MESSAGE_LENGTH = 1000
        adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="m1"))
        adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True, message_id="m1"))
        consumer = GatewayStreamConsumer(adapter, "chat", StreamConsumerConfig(buffer_only=True, cursor=""))
        consumer.on_delta(" " * 1100)
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0)  # the consumer starts and drains its first tick
        await asyncio.to_thread(consumer.finish)
        for _ in range(20):  # other coroutines on this loop must keep getting turns, past the retry's 50 ms
            await asyncio.sleep(0.01)  # health: allow HX013 -- the elapsed time IS the behaviour: the loop must keep yielding across ticks
            progress.append(1)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    runner = threading.Thread(target=lambda: asyncio.run(scenario()), daemon=True)
    runner.start()
    runner.join(timeout=10)
    assert not runner.is_alive(), "the consumer's loop spun and starved every other coroutine"
    assert len(progress) == 20


# ── Mattermost: configured post length and lost acknowledgements ──────────


def _mattermost_stream(outcomes, *, cursor=""):
    """A real MattermostAdapter (max_post_length 500, thread replies) over a fake HTTP session whose
    n-th POST answers ``outcomes[n]`` (an int status or a body-read exception), else 201 + id."""
    from gateway.config import PlatformConfig
    from plugins.platforms.mattermost.adapter import MattermostAdapter

    adapter = MattermostAdapter(PlatformConfig(extra={"max_post_length": 500, "reply_mode": "thread"}))
    adapter._api_get = AsyncMock(return_value={"root_id": "root"})
    posts, edits = [], []

    def respond(status, body, failure=None):
        resp = AsyncMock()
        resp.status, resp.json.return_value, resp.text.return_value = status, body, "invalid message"
        if failure is not None:
            resp.json.side_effect = failure
        resp.__aenter__.return_value = resp
        resp.__aexit__.return_value = False
        return resp

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        outcome = outcomes.get(len(posts))
        if isinstance(outcome, BaseException):
            return respond(201, None, outcome)
        return respond(outcome or 201, {"id": f"post-{len(posts)}"})

    def put(url, **kwargs):
        edits.append(kwargs["json"])
        return respond(200, {"id": url.split("/")[-2]})

    adapter._session = MagicMock()
    adapter._session.post.side_effect, adapter._session.put.side_effect = post, put
    consumer = GatewayStreamConsumer(adapter, "channel", metadata={"thread_id": "root"}, config=StreamConsumerConfig(
        cursor=cursor, edit_interval=0.01, buffer_threshold=1))
    return adapter, consumer, posts, edits


@pytest.mark.parametrize("cursor", [" ▉", "▉▉"])
@pytest.mark.parametrize("inline_prefix", ["", "Inline `open\n"])
@pytest.mark.asyncio
async def test_mattermost_minimum_post_length_fits_frame_cursor_and_fence(cursor, inline_prefix):
    from tests.waiting import async_wait_until

    adapter, consumer, posts, edits = _mattermost_stream({}, cursor=cursor)
    _, budget = consumer._resolve_length_budget()
    opening = inline_prefix + "```\n"
    frame = opening + ("abc def " * 2000)[:budget - len(opening) - 1] + " "
    closure = "\n```" + ("`" if inline_prefix else "")
    delta = "Next delta. "
    streamed = frame
    consumer.on_delta(frame)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: consumer.message_id is not None, timeout=5, what="the first preview")
        assert len(posts) == 1, "a streamed frame at the configured limit spilled into a second post"
        assert posts[0]["message"] == frame + cursor + closure
        consumer.on_delta(delta)
        streamed += delta
        await async_wait_until(lambda: consumer.message_id == "post-2" and consumer._turn_split_delivery,
                               timeout=5, what="the tail preview after sealing the first post")
        assert len(posts) == 2, "the next preview spilled into extra posts"
        assert posts[1]["message"] == "```\n" + delta + cursor + "\n```", "tail must reopen only the fence"
        assert [e["message"] for e in edits] == [frame + closure]
    finally:
        consumer.finish(streamed)
        await asyncio.wait_for(task, 5)

    assert len(posts) == 2 and [e["message"] for e in edits] == [frame + closure, "```\n" + delta + "\n```"]
    assert all(len(m["message"]) <= 500 for m in posts + edits)
    assert all(p["root_id"] == "root" for p in posts)
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, streamed)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.asyncio
async def test_mattermost_long_fence_preview_never_spills_into_another_post(existing):
    from tests.waiting import async_wait_until

    adapter, consumer, posts, edits = _mattermost_stream({}, cursor=" ▉")
    opening = "``````py\n"
    frame = opening + ("abc def " * 100)[:493 - len(opening) - 1] + " "
    task = asyncio.create_task(consumer.run())
    try:
        if existing:
            consumer.on_delta(opening)
            await async_wait_until(lambda: consumer.message_id is not None, timeout=5, what="initial preview")
        previous = consumer._last_edit_time
        consumer.on_delta(frame[len(opening):] if existing else frame)
        await async_wait_until(lambda: consumer._last_edit_time != previous, timeout=5, what="full preview tick")
    finally:
        consumer.finish(frame)
        await asyncio.wait_for(task, 5)

    assert len(posts) == 1, "the next update would edit only the last post, duplicating the first"
    assert (edits or posts)[-1]["message"] == frame + "\n``````"
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, frame)


@pytest.mark.parametrize("first", [201, 503])
@pytest.mark.asyncio
async def test_mattermost_rejected_fenced_head_resumes_at_source_boundary(first):
    adapter, consumer, posts, edits = _mattermost_stream({1: first, 2: 400})
    body = [f"line_{n:03d}()" for n in range(150)]
    final = "````py\n" + "\n".join(body) + "\n````"
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)

    assert len(posts) >= 3 and not edits
    visible = [line for p in (posts[:1] + posts[2:]) for line in p["message"].splitlines()
               if line.startswith("line_")]
    assert visible == body, "recovery repeated a sealed head or lost part of the tail"
    assert posts[2]["message"].startswith("````py\n"), "reopen the source fence at its original length"
    assert consumer.delivery_uncertain is (first == 503)
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, final)


@pytest.mark.parametrize("scenario", ["extends", "changed", "changed_lost", "tail_rejected", "transformed"])
@pytest.mark.asyncio
async def test_mattermost_lost_interim_ack_sends_only_unattempted_text(scenario):
    """The first preview's acknowledgement is lost: collecting continues, the final sends only text
    past the attempted prefix (or ONE labelled correction when the final rewrote it), and neither the
    consumer nor the gateway replays the uncertain prefix."""
    from gateway.session import SessionSource
    from tests.gateway.test_stale_finalize_suppression import _make_runner
    from tests.waiting import async_wait_until

    outcomes = {1: TimeoutError(), 2: {"changed_lost": TimeoutError(), "tail_rejected": 400}.get(scenario)}
    adapter, consumer, posts, edits = _mattermost_stream(outcomes)
    prefix, tail = "a" * 200, "b" * 100
    changed = scenario.startswith("changed") or scenario == "transformed"
    final = ("replacement " + "z" * 180 + tail) if changed else prefix + tail
    consumer.on_delta(prefix)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: consumer._preview_uncertain, timeout=5, what="the lost first acknowledgement")
    consumer.on_delta(tail)
    consumer.finish(final)
    await asyncio.wait_for(task, 5)

    correction = "Correction: Earlier text may appear again because delivery was not confirmed.\n\n"
    assert [p["message"] for p in posts] == [prefix, correction + final if changed else tail]
    assert all(p["root_id"] == "root" and p["props"]["disable_mentions"] for p in posts) and not edits
    # Settled around the unconfirmed prefix; only a fully acknowledged correction confirms the answer.
    assert consumer.owns_uncertain_final
    assert consumer.delivery_uncertain is (scenario not in {"changed", "transformed"})

    runner = _make_runner(adapter)
    turn = SimpleNamespace(stream_consumer_holder=[consumer], session_key="mm-turn", source=SessionSource(
        platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root"))
    response = {"final_response": final, "messages": [{"role": "assistant", "content": final}],
                "response_transformed": scenario == "transformed"}
    for _ in range(2):
        await runner._run_agent_mark_streamed_delivery(response, turn)
    assert response["already_sent"] is True, "the gateway's full send would replay the uncertain prefix"
    assert len(posts) == 2 and not edits
    assert response["final_response"] == response["messages"][0]["content"] == final


@pytest.mark.parametrize("scenario", ["extends", "rewritten", "transformed"])
@pytest.mark.asyncio
async def test_mattermost_overflow_head_lost_ack_owns_the_sealed_head(scenario):
    """The stream overflows before its first preview and the sealed head's acknowledgement is lost:
    a final that rewrites that head gets ONE labelled correction, and neither the consumer nor the
    gateway replays the uncertain head through the full-response path."""
    from gateway.session import SessionSource
    from tests.gateway.test_stale_finalize_suppression import _make_runner
    from tests.waiting import async_wait_until

    adapter, consumer, posts, edits = _mattermost_stream({1: TimeoutError()})
    streamed = " ".join(f"word{i:03d}" for i in range(90)) + "\n"  # overflows one 500-char post
    final = streamed + "Done." if scenario == "extends" else "Rewritten opening. " + streamed[200:]
    consumer.on_delta(streamed)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: len(posts) >= 2, timeout=5, what="the sealed head and the live tail preview")
    consumer.finish(final)
    await asyncio.wait_for(task, 5)

    correction = "Correction: Earlier text may appear again because delivery was not confirmed.\n\n"
    assert posts[0]["message"].startswith("word000") and posts[1]["message"].strip().endswith("word089")
    if scenario == "extends":
        assert len(posts) == 2 and [e["message"] for e in edits][-1].endswith("Done.")
    else:
        assert posts[2]["message"].startswith(correction) and not edits
        corrected = "".join(p["message"] for p in posts[2:])  # the whole labelled answer, exactly once
        assert "".join(corrected.split()) == "".join((correction + final).split())
        assert consumer.delivery_uncertain is False, "a fully acknowledged correction confirms the answer"
    assert all(p["root_id"] == "root" and p["props"]["disable_mentions"] for p in posts)
    assert consumer.owns_uncertain_final

    sent, edited = len(posts), len(edits)
    runner = _make_runner(adapter)
    turn = SimpleNamespace(stream_consumer_holder=[consumer], session_key="mm-turn", source=SessionSource(
        platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root"))
    response = {"final_response": final, "messages": [{"role": "assistant", "content": final}],
                "response_transformed": scenario == "transformed"}
    for _ in range(2):
        await runner._run_agent_mark_streamed_delivery(response, turn)
    assert response["already_sent"] is True, "the gateway's full send would replay the uncertain head"
    assert (len(posts), len(edits)) == (sent, edited)


@pytest.mark.asyncio
async def test_mattermost_done_tick_split_lost_head_ack_and_failed_tail_not_replayed():
    """The whole answer overflows on the done tick: the sealed head's acknowledgement is lost and the
    tail post is rejected. Only the rejected tail moves to the final lane;
    the gateway must not replay the unconfirmed head."""
    from gateway.session import SessionSource
    from tests.gateway.test_stale_finalize_suppression import _make_runner

    adapter, consumer, posts, edits = _mattermost_stream({1: TimeoutError(), 2: 400})
    final = " ".join(f"word{i:03d}" for i in range(90))  # overflows one 500-char post
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)

    assert len(posts) == 2 and not edits, "the head or the tail was sent again inside the consumer"
    assert posts[0]["message"].startswith("word000") and posts[1]["message"].endswith("word089")
    assert consumer.owns_uncertain_final and consumer.delivery_uncertain is True

    runner = _make_runner(adapter)
    turn = SimpleNamespace(stream_consumer_holder=[consumer], session_key="mm-turn", source=SessionSource(
        platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root"))
    response = {"final_response": final, "messages": [{"role": "assistant", "content": final}]}
    await runner._run_agent_mark_streamed_delivery(response, turn)
    assert response.get("already_sent") is not True
    correction = response["delivery_fallback_text"]
    assert correction.startswith("Correction:") and "word000" not in correction
    assert correction.endswith("word089")
    assert response["delivery_uncertain"] is True and len(posts) == 2


@pytest.mark.parametrize("cursor_size", [495, 500, 501])
@pytest.mark.asyncio
async def test_mattermost_overlong_cursor_cannot_exhaust_frame(cursor_size):
    from tests.waiting import async_wait_until

    adapter, consumer, posts, edits = _mattermost_stream({}, cursor="▉" * cursor_size)
    original = consumer.cfg
    _, budget = consumer._resolve_length_budget()
    assert budget > 0  # don't run a non-progressing splitter on regression
    preview = "Bounded preview. " * 8
    consumer.on_delta(preview)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: consumer.message_id is not None, timeout=5, what="the preview")
    finally:
        consumer.finish(preview + "Done.")
        await asyncio.wait_for(task, 5)
    assert original.cursor == "▉" * cursor_size
    assert [p["message"] for p in posts] == [preview]
    assert [e["message"] for e in edits] == [preview + "Done."]
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, preview + "Done.")


@pytest.mark.parametrize(("count", "rejected", "media"), [
    (90, 1, False), (90, 2, False), (200, 2, False), (200, 2, True),
])
@pytest.mark.asyncio
async def test_mattermost_rejected_split_never_replays_confirmed_text(count, rejected, media):
    import re

    adapter, consumer, posts, edits = _mattermost_stream({rejected: 400})
    final = " ".join(f"word{i:03d}" for i in range(count))
    expected = final
    if media:
        final = final.replace(" word005", "\nMEDIA:/path/chart.png\nword005")
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)
    if (count, rejected) == (90, 2):
        assert len(posts) == 2
        handoff = consumer.take_delivery_fallback(final)
        assert handoff
        correction = handoff["delivery_fallback_text"]
        assert correction.startswith("Correction:") and consumer.take_delivery_fallback(final) is None
        assert (await adapter.send("channel", correction, metadata={"thread_id": "root"})).success
    accepted = [p["message"] for n, p in enumerate(posts, 1) if n != rejected]
    if (count, rejected) == (90, 2):
        accepted[-1] = accepted[-1].split("\n\n", 1)[1]
    if media:
        assert len(posts) >= 3 and consumer.final_content_delivered
    if not consumer.final_content_delivered:
        assert not accepted, "the gateway fallback would repeat a confirmed post"
        return
    visible = "".join(re.sub(r" \(\d+/\d+\)$", "", s) for s in accepted)
    assert "".join(visible.split()) == "".join(expected.split())
    assert not consumer.delivery_uncertain and not edits
    assert all(len(p["message"]) <= 500 and p["root_id"] == "root" for p in posts)
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, final)


@pytest.mark.asyncio
async def test_mattermost_lost_split_after_sealed_preview_does_not_replay_head():
    from tests.waiting import async_wait_until

    adapter, consumer, posts, edits = _mattermost_stream({2: TimeoutError(), 3: 400})
    start = "preview " * 24 + "\n"
    rest = " ".join(f"word{i:03d}" for i in range(110)) + "\n"
    consumer.on_delta(start)
    task = asyncio.create_task(consumer.run())
    try:
        await async_wait_until(lambda: consumer.message_id == "post-1", timeout=5, what="preview")
        consumer.on_delta(rest)
        await async_wait_until(lambda: len(posts) >= 3, timeout=5, what="rejected split tail")
    finally:
        consumer.finish(start + rest)
        await asyncio.wait_for(task, 5)
    assert edits and len(posts) == 4
    assert posts[3]["message"].strip() == posts[2]["message"].strip()
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, start + rest)


@pytest.mark.parametrize("raw_limit", [500, 503])
def test_small_limit_stream_budget_unchanged_without_adapter_opt_in(raw_limit):
    """Only an adapter that opts in fits a frame plus cursor and fence under a limit near 500;
    every other adapter keeps the generic 500-floor budget and its split boundaries."""
    adapter = MagicMock()
    adapter.MAX_MESSAGE_LENGTH = raw_limit
    consumer = GatewayStreamConsumer(adapter, "chat", config=StreamConsumerConfig(cursor=" ▉"))

    assert consumer._resolve_length_budget()[1] == max(500, raw_limit - len(" ▉") - 100) == 500



async def _assert_gateway_does_not_replay(adapter, consumer, posts, edits, final):
    from gateway.session import SessionSource
    from tests.gateway.test_stale_finalize_suppression import _make_runner

    sent, edited = len(posts), len(edits)
    runner = _make_runner(adapter)
    turn = SimpleNamespace(stream_consumer_holder=[consumer], session_key="mm-turn", source=SessionSource(
        platform=adapter.platform, chat_id="channel", chat_type="group", thread_id="root"))
    response = {"final_response": final, "messages": [{"role": "assistant", "content": final}]}
    await runner._run_agent_mark_streamed_delivery(response, turn)
    assert response.get("already_sent") is True, "the gateway's full send would replay the uncertain head"
    assert (len(posts), len(edits)) == (sent, edited)


@pytest.mark.asyncio
async def test_mattermost_lost_first_head_then_rejected_head_sends_only_source_after_it():
    """A final splitting into 3+ sealed heads: the first head's acknowledgement is lost, the second is
    rejected, later sends work. Only source past the uncertain head follows, exactly once."""
    import re

    adapter, consumer, posts, edits = _mattermost_stream({1: TimeoutError(), 2: 400})
    final = " ".join(f"word{i:03d}" for i in range(200))  # four chunks at max_post_length 500
    consumer.on_delta(final)
    consumer.finish(final)
    await asyncio.wait_for(consumer.run(), 5)

    head = " ".join(re.findall(r"word\d{3}", posts[0]["message"]))
    assert len(posts) >= 3 and posts[1]["message"].startswith(final[len(head) + 1:][:7]), "head 2 was not the rejected one"
    # The fallback continuation may cut mid-word; together its posts are exactly the source after the head.
    assert "".join(p["message"] for p in posts[2:]) == final[len(head):].lstrip(), "head replayed or text lost"
    assert all(p["root_id"] == "root" for p in posts) and not edits
    assert consumer.owns_uncertain_final and consumer.delivery_uncertain is True
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, final)


@pytest.mark.parametrize("shape", ["prose", "fenced", "fenced_sealed"])
@pytest.mark.asyncio
async def test_mattermost_lost_head_final_replacing_unattempted_suffix_edits_the_tail(shape):
    """The sealed head's acknowledgement is lost, the tail preview is acknowledged, then a delta that
    was never sent is replaced by the authoritative final: the tail is edited, no correction is sent.
    A fence reopened by the splitter must not make the queued suffix count as attempted source."""
    from tests.waiting import async_wait_until

    adapter, consumer, posts, edits = _mattermost_stream({1: TimeoutError()})
    streamed = " ".join(f"word{i:03d}" for i in range(90)) + "\n"  # overflows one 500-char post
    if shape != "prose":
        streamed = "```python\n" + streamed + "```\n"
    consumer.on_delta(streamed)
    task = asyncio.create_task(consumer.run())
    await async_wait_until(lambda: consumer._message_id not in (None, "__no_edit__"), timeout=5,
                           what="the acknowledged tail preview")
    if shape == "fenced_sealed":
        # Overflow the acknowledged tail once more before queuing the unattempted suffix.
        growth = " ".join(f"word{i:03d}" for i in range(90, 135)) + "\n"
        streamed += growth
        consumer.on_delta(growth)
        await async_wait_until(lambda: consumer._message_id == "post-3", timeout=5,
                               what="the acknowledged tail after sealing the previous preview")
    final = streamed + "Final suffix."
    preview = posts[-1]["message"].rstrip()
    sent = len(posts)
    consumer.on_delta("draft suffix never sent")
    consumer.finish(final)
    await asyncio.wait_for(task, 5)

    assert len(posts) == sent, "a labelled correction replayed the whole answer"
    assert edits and edits[-1]["message"] == preview + "\nFinal suffix."
    assert all(len(m["message"]) <= 500 for m in posts + edits)
    assert not any("draft suffix" in m["message"] for m in posts + edits)
    assert consumer.owns_uncertain_final
    await _assert_gateway_does_not_replay(adapter, consumer, posts, edits, final)
