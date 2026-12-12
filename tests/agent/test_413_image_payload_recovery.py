"""Regression tests: HTTP 413 recovery must score progress in BYTES.

Bug (#88960 / #47339): a 413 is a *byte*-size error, but the recovery loop in
``agent/conversation_loop.py`` scored compression progress with
``estimate_messages_tokens_rough``, which deliberately prices every image at
a flat per-image token cost so screenshots don't trigger premature
compaction.  When the payload is image-dominated that progress test can never
be satisfied: in the reporting session two ``vision_analyze`` results were
5,627,202 bytes — 96.6% of the request body — while contributing only ~3K of
the ~80K token estimate.  Compaction (post-#97160) frees those megabytes, but
the token-scored check reported "no progress", burned all three attempts, and
wedged the session permanently at 13% context usage.

The fix: the 413 no-progress check measures ``serialized_messages_bytes``
(exact, free) before and after each compression pass, never the token
estimate.  These tests assert that invariant directly.
"""

import pytest

from agent.message_sanitization import serialized_messages_bytes


def _data_url_image(size_bytes: int) -> dict:
    """An image part whose inline data URL is ~``size_bytes`` long."""
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + ("A" * size_bytes)},
    }


def _tool_msg_with_image(size_bytes: int, text: str = "screenshot captured") -> dict:
    return {
        "role": "tool",
        "tool_call_id": "call_abc123",
        "content": [
            {"type": "text", "text": text},
            _data_url_image(size_bytes),
        ],
    }


class TestSerializedMessagesBytes:
    def test_counts_inline_data_url_payloads(self):
        small = serialized_messages_bytes([_tool_msg_with_image(1_000)])
        huge = serialized_messages_bytes([_tool_msg_with_image(3_000_000)])
        assert huge - small == pytest.approx(3_000_000 - 1_000, abs=64)


    def test_utf8_bytes_not_codepoints(self):
        ascii_msgs = [{"role": "user", "content": "aaaa"}]
        utf8_msgs = [{"role": "user", "content": "éééé"}]  # 2 bytes each in UTF-8
        assert serialized_messages_bytes(utf8_msgs) > serialized_messages_bytes(
            ascii_msgs
        )

    def test_degenerate_input(self):
        assert serialized_messages_bytes([]) == 0
        assert serialized_messages_bytes("not-a-list") == 0  # type: ignore[arg-type]

    def test_never_raises_on_non_serializable_content(self):
        class Weird:
            pass

        messages = [{"role": "tool", "content": Weird()}]
        assert serialized_messages_bytes(messages) > 0


def _user_msg_with_images(count: int, size_bytes: int) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "analyze these photos"},
            *(_data_url_image(size_bytes) for _ in range(count)),
        ],
    }


class TestMultiImage413Shrink:
    """HTTP 413 with multiple user-attached images shrinks images to a total byte budget before compaction."""

    def test_total_budget_shrinks_multiple_images_individually_under_4mb(self, monkeypatch):
        from agent.conversation_compression_image_shrink import (
            count_inline_image_bytes,
            try_shrink_image_parts_in_messages,
        )

        # 8 images × 3.5 MB each = 28 MB total; every single image is under the 4 MB per-image cap.
        history_msg = _user_msg_with_images(8, 3_500_000)
        original_parts = list(history_msg["content"])
        api_msg = history_msg.copy()

        seen_budgets: list[int] = []
        seen_force_jpeg: list[bool] = []

        def _fake_resize(path, *, mime_type=None, max_base64_bytes=0, max_dimension=None, force_jpeg=False):
            seen_budgets.append(max_base64_bytes)
            seen_force_jpeg.append(force_jpeg)
            return "data:image/jpeg;base64," + ("B" * min(max_base64_bytes - 32, 400_000))

        monkeypatch.setattr("tools.vision_tools._resize_image_for_vision", _fake_resize)

        assert try_shrink_image_parts_in_messages(
            [api_msg], max_dimension=2048, max_total_bytes=6 * 1024 * 1024, force_jpeg=True
        ) is True

        count, new_bytes = count_inline_image_bytes([api_msg])
        assert count == 8
        assert new_bytes < 6 * 1024 * 1024
        assert len(seen_budgets) == 8
        assert all(b == (6 * 1024 * 1024) // 8 for b in seen_budgets)
        assert all(seen_force_jpeg)
        # Copy-on-write: persistent history parts remain untouched.
        assert history_msg["content"] == original_parts

    def test_recover_413_shrinks_attached_images_before_compacting_history(self, monkeypatch):
        from types import SimpleNamespace
        from agent.conversation_compression_image_shrink import (
            count_inline_image_bytes,
            try_shrink_image_parts_in_messages,
        )
        from agent.turn_overflow import _Recovery, _recover_payload_too_large
        from agent.turn_retry_state import TurnRetryState

        # 8 × 3 MB = 24 MB inline images.
        api_msgs = [_user_msg_with_images(8, 3_000_000)]
        statuses: list[str] = []
        compress_called = []

        def _fake_resize(path, *, mime_type=None, max_base64_bytes=0, max_dimension=None, force_jpeg=False):
            # Step 1 (6 MiB / 8 = 768 KiB) → 500 KiB each (~4 MB total); Step 2 (2 MiB / 8 = 256 KiB) → 180 KiB each (~1.4 MB).
            return "data:image/jpeg;base64," + ("C" * max(1000, max_base64_bytes - 100_000))

        monkeypatch.setattr("tools.vision_tools._resize_image_for_vision", _fake_resize)

        fake_agent = SimpleNamespace(
            model="claude-opus-5.5",
            log_prefix="",
            tools=[],
            _try_shrink_image_parts_in_messages=try_shrink_image_parts_in_messages,
            _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
            _buffer_diagnostic_status=statuses.append,
            _flush_status_buffer=lambda: None,
            _vprint=lambda *a, **k: None,
            _persist_session=lambda *a, **k: None,
        )

        retry = TurnRetryState()

        def _make_state():
            st = _Recovery(
                agent=fake_agent,
                api_messages=api_msgs,
                system_message="sys",
                effective_task_id=None,
                api_call_count=1,
                max_compression_attempts=3,
                messages=list(api_msgs),
                active_system_prompt="sys",
                conversation_history=[],
                approx_tokens=5000,
                compression_attempts=0,
            )
            monkeypatch.setattr(st, "compress", lambda *a, **k: compress_called.append(True) or None)
            return st

        # First 413: shrinks to 6 MiB budget and retries immediately without compressing history.
        v1 = _recover_payload_too_large(_make_state(), retry)
        assert v1.action == "continue"
        assert retry.payload_image_shrink_step == 1
        assert compress_called == []
        _, bytes_after_1 = count_inline_image_bytes(api_msgs)
        assert bytes_after_1 <= 6 * 1024 * 1024

        # Second 413 (tighter provider cap): shrinks again to 2 MiB budget without compressing history.
        v2 = _recover_payload_too_large(_make_state(), retry)
        assert v2.action == "continue"
        assert retry.payload_image_shrink_step == 2
        assert compress_called == []
        _, bytes_after_2 = count_inline_image_bytes(api_msgs)
        assert bytes_after_2 <= 2 * 1024 * 1024

        # Third 413 (still rejected even at <= 2 MiB, and history cannot shrink): graceful attachment error,
        # never marking compression_exhausted=True (which would auto-reset a healthy session).
        v3 = _recover_payload_too_large(_make_state(), retry)
        assert v3.action == "return"
        assert v3.result is not None
        assert v3.result.get("compression_exhausted") is not True
        assert "attached image" in v3.result["final_response"].lower()
        assert "fewer images" in v3.result["final_response"].lower()

    def test_small_image_in_text_413_keeps_standard_compression_exhausted(self, monkeypatch):
        from types import SimpleNamespace
        from agent.conversation_compression_image_shrink import try_shrink_image_parts_in_messages
        from agent.turn_overflow import _Recovery, _recover_payload_too_large
        from agent.turn_retry_state import TurnRetryState

        # A tiny 5 KB icon beside 100 KB of uncompressible text must NOT be blamed as oversized images.
        api_msgs = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "x" * 100_000},
                _data_url_image(5_000),
            ],
        }]
        fake_agent = SimpleNamespace(
            model="claude-opus-5.5",
            log_prefix="",
            tools=[],
            _try_shrink_image_parts_in_messages=try_shrink_image_parts_in_messages,
            _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
            _buffer_diagnostic_status=lambda *a, **k: None,
            _flush_status_buffer=lambda: None,
            _vprint=lambda *a, **k: None,
            _persist_session=lambda *a, **k: None,
        )
        retry = TurnRetryState()
        st = _Recovery(
            agent=fake_agent,
            api_messages=api_msgs,
            system_message="sys",
            effective_task_id=None,
            api_call_count=1,
            max_compression_attempts=3,
            messages=list(api_msgs),
            active_system_prompt="sys",
            conversation_history=[],
            approx_tokens=30_000,
            compression_attempts=0,
        )
        monkeypatch.setattr(st, "compress", lambda *a, **k: None)

        verdict = _recover_payload_too_large(st, retry)
        assert verdict.action == "return"
        assert verdict.result is not None
        assert verdict.result.get("compression_exhausted") is True
        assert "attached image" not in verdict.result["final_response"].lower()

    def test_end_to_end_413_shrink_ladder_does_not_burn_api_max_retries(self, monkeypatch):
        """With api_max_retries=2, both 6 MiB and 2 MiB shrink passes still send the resized request."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from run_agent import AIAgent

        def _fake_resize(path, *, mime_type=None, max_base64_bytes=0, max_dimension=None, force_jpeg=False):
            return "data:image/jpeg;base64," + ("R" * max(1000, max_base64_bytes - 100_000))

        monkeypatch.setattr("tools.vision_tools._resize_image_for_vision", _fake_resize)

        sent_sizes: list[int] = []

        def _fake_create(**kwargs):
            size = serialized_messages_bytes(kwargs.get("messages") or [])
            sent_sizes.append(size)
            if size > 3 * 1024 * 1024:
                err = Exception("Request Entity Too Large")
                err.status_code = 413
                raise err
            msg = SimpleNamespace(content="Analyzed all 8 photos.", tool_calls=None, reasoning_content=None, reasoning=None)
            choice = SimpleNamespace(message=msg, finish_reason="stop")
            return SimpleNamespace(choices=[choice], model="test/model", usage=None)

        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
        ):
            agent = AIAgent(
                model="anthropic/claude-sonnet-4",
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            agent.client = MagicMock()
            agent.client.chat.completions.create.side_effect = _fake_create
            agent._cached_system_prompt = "You are helpful."
            agent._use_prompt_caching = False
            agent.compression_enabled = True
            agent.save_trajectories = False
            agent._api_max_retries = 2
            agent._model_supports_vision = lambda: True

            user_content = [
                {"type": "text", "text": "Analyze these 8 photos"},
                *(_data_url_image(3_000_000) for _ in range(8)),
            ]
            result = agent.run_conversation(user_message=user_content)

        assert result["completed"] is True
        assert result["final_response"] == "Analyzed all 8 photos."
        # Call 1 (~24 MB) -> 413 -> shrink to 6 MiB; Call 2 (~5.5 MB) -> 413 -> shrink to 2 MiB; Call 3 (~1.4 MB) -> 200 OK.
        assert len(sent_sizes) == 3
        assert sent_sizes[0] > 20 * 1024 * 1024
        assert sent_sizes[1] <= 6 * 1024 * 1024
        assert sent_sizes[2] <= 2 * 1024 * 1024


