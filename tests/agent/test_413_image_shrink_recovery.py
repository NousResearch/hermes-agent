"""Tests for HTTP 413 inline-image shrink recovery, byte-progress gating, and
session-reset protection when a single oversized user turn exceeds a provider's
request-body limit (e.g. Nous Inference's 10 MB edge cap).
"""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

PIL = pytest.importorskip("PIL", reason="Pillow required for real image-shrink tests")
from PIL import Image

from agent.error_classifier import FailoverReason
from agent.message_sanitization import serialized_messages_bytes
from agent.turn_overflow import _Recovery, _recover_payload_too_large
from agent.turn_retry_state import TurnRetryState
from run_agent import AIAgent


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda *_a, **_k: None)
    from agent import retry_utils as _retry_utils

    monkeypatch.setattr(_retry_utils, "jittered_backoff", lambda *a, **k: 0.0)


def _make_noisy_png_data_url(width: int, height: int, *, seed: int = 1) -> str:
    """Deterministic high-entropy PNG that compresses poorly as lossless PNG
    (like a 3D render or detailed desktop screenshot) and well as JPEG."""
    # Uncompressed PNG (compress_level=0) stays proportional to raw pixels (~3 B/px -> ~4 B/px b64)
    # and re-encodes to ~5-15x smaller JPEG via Pillow's real encoder.
    tile_w, tile_h = min(width, 128), min(height, 128)
    rng = bytearray(tile_w * tile_h * 3)
    state = (seed * 2654435761) & 0xFFFFFFFF
    for i in range(len(rng)):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        rng[i] = (state >> 24) & 0xFF
    tile = Image.frombytes("RGB", (tile_w, tile_h), bytes(rng))
    if (width, height) == (tile_w, tile_h):
        img = tile
    else:
        img = Image.new("RGB", (width, height))
        for y in range(0, height, tile_h):
            for x in range(0, width, tile_w):
                shift = ((x // tile_w) * 37 + (y // tile_h) * 73) & 0xFF
                shifted = tile.point(lambda p, s=shift: (p + s) & 0xFF)
                img.paste(shifted, (x, y))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=0)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_413(message: str = "Error code: 413 - {'status': 413, 'message': \"Request in excess of 10MB. That's too big.\"}"):
    err = Exception(message)
    err.status_code = 413
    return err


def _mock_response(content="Looks great", finish_reason="stop", tool_calls=None):
    msg = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning_content=None,
        reasoning=None,
    )
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    resp = SimpleNamespace(choices=[choice], model="google/gemini-4-neon")
    resp.usage = None
    return resp


def _new_test_agent() -> AIAgent:
    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "read_file tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=tool_defs),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://inference-api.nousresearch.com/v1",
            provider="nous",
            model="google/gemini-4-neon",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        a._cached_system_prompt = "You are helpful."
        a._use_prompt_caching = False
        a._model_supports_vision = lambda: True
        a.compression_enabled = True
        a.save_trajectories = False
        return a


class TestParsePayloadLimitBytes:
    @pytest.mark.parametrize(
        "msg,expected",
        [
            ("Error code: 413 - {'status': 413, 'message': \"Request in excess of 10MB. That's too big.\"}", 10 * 1024 * 1024),
            ("Payload exceeds maximum size of 20 MiB", 20 * 1024 * 1024),
            ("Request body larger than 5.5 MB", int(5.5 * 1024 * 1024)),
            ("Request entity too large: max body size is 4194304 bytes", 4_194_304),
            ("Content length 18900000 bytes exceeds limit of 10485760 bytes", 10_485_760),
            ("18.5 MB exceeds 10 MB maximum", 10 * 1024 * 1024),
            ("Body exceeds 4096 KB cap", 4096 * 1024),
        ],
    )
    def test_parses_declared_limits(self, msg, expected):
        from agent.compaction.conversation_compression_image_shrink import parse_payload_limit_bytes

        assert parse_payload_limit_bytes(msg) == expected

    @pytest.mark.parametrize(
        "msg",
        [
            "",
            "413 Request Entity Too Large",
            "Error 413: payload too large (request id 123456)",
            "Prompt is 250000 tokens over 200000 token window",
            "chunk size 1 KB invalid",
            "limit 5000 GB invalid",
        ],
    )
    def test_ignores_missing_or_unrelated_numbers(self, msg):
        from agent.compaction.conversation_compression_image_shrink import parse_payload_limit_bytes

        assert parse_payload_limit_bytes(msg) is None


class TestComputePayloadImageTargetBytes:
    def test_two_large_images_against_10mb_cap(self):
        from agent.compaction.conversation_compression_image_shrink import compute_payload_image_target_bytes

        msgs = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "inspect these"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 8_000_000}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "B" * 10_000_000}},
            ],
        }]
        total = serialized_messages_bytes(msgs)
        target = compute_payload_image_target_bytes(
            msgs, total_serialized_bytes=total,
            error_msg="Request in excess of 10MB. That's too big.",
        )
        assert target is not None
        assert 128 * 1024 <= target <= 3_800_000

    def test_aggregate_sub_4mb_images_still_get_budget(self):
        from agent.compaction.conversation_compression_image_shrink import compute_payload_image_target_bytes

        msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 2_800_000}}
                for _ in range(4)
            ],
        }]
        total = serialized_messages_bytes(msgs)
        target = compute_payload_image_target_bytes(
            msgs, total_serialized_bytes=total,
            error_msg="Request in excess of 10MB. That's too big.",
        )
        assert target is not None
        assert target < 2_800_000

    def test_water_fill_spares_tiny_icon_beside_large_screenshots(self):
        from agent.compaction.conversation_compression_image_shrink import compute_payload_image_target_bytes

        msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "S" * 50_000}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 8_000_000}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "B" * 9_000_000}},
            ],
        }]
        total = serialized_messages_bytes(msgs)
        target = compute_payload_image_target_bytes(
            msgs, total_serialized_bytes=total,
            error_msg="Request in excess of 10MB. That's too big.",
        )
        assert target is not None
        assert target > 50_000
        # Water-filling gives the two large images ~half of (7 MiB - 50 KiB), larger than an equal 3-way split.
        assert target > 2_500_000

    def test_tiny_thumbnail_in_huge_text_returns_none(self):
        from agent.compaction.conversation_compression_image_shrink import compute_payload_image_target_bytes

        msgs = [
            {"role": "user", "content": "x" * 12_000_000},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "text", "text": "thumb"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "a" * 2_000}},
            ]},
        ]
        total = serialized_messages_bytes(msgs)
        assert compute_payload_image_target_bytes(msgs, total_serialized_bytes=total, error_msg="413") is None

    def test_unknown_cap_progressive_pass_tightens(self):
        from agent.compaction.conversation_compression_image_shrink import compute_payload_image_target_bytes

        msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400_000}}
                for _ in range(5)
            ],
        }]
        total = serialized_messages_bytes(msgs)
        t1 = compute_payload_image_target_bytes(msgs, total_serialized_bytes=total, error_msg="413", aggressive=False)
        t2 = compute_payload_image_target_bytes(msgs, total_serialized_bytes=total, error_msg="413", aggressive=True)
        assert t1 is not None and t2 is not None
        assert t2 <= t1 < 400_000


class TestRealPillow413Shrink:
    def test_force_jpeg_shrinks_large_png_while_preserving_copy_on_write(self):
        from agent.compaction.conversation_compression_image_shrink import try_shrink_image_parts_in_messages

        big_png = _make_noisy_png_data_url(1600, 1000, seed=7)
        assert len(big_png) > 4_000_000
        history_part = {"type": "image_url", "image_url": {"url": big_png}}
        history_msg = {"role": "user", "content": [history_part]}
        api_msg = history_msg.copy()

        changed = try_shrink_image_parts_in_messages(
            [api_msg], target_bytes=1_500_000, force_jpeg=True, allow_partial=True,
        )
        assert changed is True
        new_url = api_msg["content"][0]["image_url"]["url"]
        assert new_url.startswith("data:image/jpeg;base64,")
        assert len(new_url) <= 1_500_000
        # Canonical history stayed untouched (copy-on-write invariant).
        assert history_msg["content"][0] is history_part
        assert history_part["image_url"]["url"] == big_png

    def test_allow_partial_succeeds_when_one_image_shrinks_materially_and_one_is_corrupt(self):
        from agent.compaction.conversation_compression_image_shrink import try_shrink_image_parts_in_messages

        big_png = _make_noisy_png_data_url(1200, 900, seed=11)
        assert len(big_png) > 2_000_000
        corrupt = "data:image/png;base64," + "Z" * 600_000
        msgs_strict = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": big_png}},
                {"type": "image_url", "image_url": {"url": corrupt}},
            ],
        }]
        msgs_partial = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": big_png}},
                {"type": "image_url", "image_url": {"url": corrupt}},
            ],
        }]
        assert try_shrink_image_parts_in_messages(msgs_strict, target_bytes=500_000, force_jpeg=True, allow_partial=False) is False
        assert try_shrink_image_parts_in_messages(msgs_partial, target_bytes=500_000, force_jpeg=True, allow_partial=True) is True
        assert msgs_partial[0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


class TestEndToEnd413ImageShrinkRecovery:
    def test_nous_10mb_413_shrinks_two_large_pngs_without_compressing(self):
        """Reproducer for the real incident: two large PNGs push the body over
        Nous Inference's 10 MB cap. Recovery must shrink both to JPEGs and retry
        with zero history compression."""
        agent = _new_test_agent()
        img1 = _make_noisy_png_data_url(1600, 1000, seed=1)
        img2 = _make_noisy_png_data_url(1600, 1000, seed=2)
        assert len(img1) + len(img2) > 10 * 1024 * 1024

        sent_payloads = []
        sent_bytes = []

        def _fake_create(**kwargs):
            body_bytes = serialized_messages_bytes(kwargs["messages"])
            sent_bytes.append(body_bytes)
            sent_payloads.append(
                [dict(m, content=list(m["content"]) if isinstance(m.get("content"), list) else m.get("content")) for m in kwargs["messages"]]
            )
            if body_bytes > 10 * 1024 * 1024:
                raise _make_413()
            return _mock_response(content="Water reflections look great")

        agent.client.chat.completions.create.side_effect = _fake_create
        prefill = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"prior turn {i}"}
            for i in range(10)
        ]
        user_msg = [
            {"type": "text", "text": "look at the details on the water in these"},
            {"type": "image_url", "image_url": {"url": img1}},
            {"type": "image_url", "image_url": {"url": img2}},
        ]

        with (
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(user_msg, conversation_history=prefill)

        mock_compress.assert_not_called()
        assert result["completed"] is True
        assert result["final_response"] == "Water reflections look great"
        assert len(sent_payloads) == 2
        assert sent_bytes[0] > 10 * 1024 * 1024
        assert sent_bytes[1] < 10 * 1024 * 1024
        retried_user = [m for m in sent_payloads[1] if m.get("role") == "user"][-1]
        img_urls = [
            p["image_url"]["url"]
            for p in retried_user["content"]
            if isinstance(p, dict) and p.get("type") == "image_url"
        ]
        assert len(img_urls) == 2
        assert all(u.startswith("data:image/jpeg;base64,") for u in img_urls)

    def test_aggregate_sub_4mb_images_shrink_and_cache_across_tool_iteration(self):
        """Four individually sub-4 MB PNGs exceed a 4 MB body cap. Pass 1 shrinks
        them; then the model makes a tool call, and the next iteration reuses the
        cached shrunk JPEGs without triggering a second 413 (keeping the prompt
        cache prefix bit-identical)."""
        agent = _new_test_agent()
        imgs = [_make_noisy_png_data_url(800, 600, seed=20 + i) for i in range(4)]
        assert all(len(u) < 4 * 1024 * 1024 for u in imgs)
        assert sum(len(u) for u in imgs) > 4 * 1024 * 1024

        tc = SimpleNamespace(
            id="tc_1",
            type="function",
            function=SimpleNamespace(name="read_file", arguments="{}"),
        )
        sent_payloads = []

        def _fake_create(**kwargs):
            body_bytes = serialized_messages_bytes(kwargs["messages"])
            sent_payloads.append(
                [dict(m, content=list(m["content"]) if isinstance(m.get("content"), list) else m.get("content")) for m in kwargs["messages"]]
            )
            if body_bytes > 4 * 1024 * 1024:
                raise _make_413("413 Request Entity Too Large: body exceeds 4MB")
            if len(sent_payloads) == 2:
                return _mock_response(content="", finish_reason="tool_calls", tool_calls=[tc])
            return _mock_response(content="Analyzed all 4 images")

        agent.client.chat.completions.create.side_effect = _fake_create
        user_msg = [
            {"type": "text", "text": "compare all four"},
            *[{"type": "image_url", "image_url": {"url": u}} for u in imgs],
        ]

        with (
            patch("tools.calls.handle_function_call", return_value="file contents"),
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(user_msg)

        mock_compress.assert_not_called()
        assert result["completed"] is True
        assert result["final_response"] == "Analyzed all 4 images"
        # Call 1: 413 -> shrink. Call 2: tool_calls. Call 3: post-tool reply (NO 413!).
        assert len(sent_payloads) == 3

        def _urls(payload):
            u_msg = [m for m in payload if m.get("role") == "user"][-1]
            return [p["image_url"]["url"] for p in u_msg["content"] if isinstance(p, dict) and p.get("type") == "image_url"]

        assert _urls(sent_payloads[1]) == _urls(sent_payloads[2])

    def test_cached_shrink_is_route_scoped(self):
        """Switching provider/model must not degrade images for a more lenient route."""
        from agent.compaction.conversation_compression_image_shrink import (
            apply_cached_image_shrinks,
            record_shrunk_image_replacements,
        )

        agent = SimpleNamespace(provider="nous", base_url="https://inference-api.nousresearch.com/v1", model="google/gemini-4-neon")
        orig = "data:image/png;base64," + "X" * 1000
        shrunk = "data:image/jpeg;base64," + "Y" * 200
        record_shrunk_image_replacements(agent, {orig: shrunk})

        same_route_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": orig}}]}]
        assert apply_cached_image_shrinks(agent, same_route_msgs) == 1
        assert same_route_msgs[0]["content"][0]["image_url"]["url"] == shrunk

        agent.provider = "anthropic"
        agent.base_url = "https://api.anthropic.com"
        other_route_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": orig}}]}]
        assert apply_cached_image_shrinks(agent, other_route_msgs) == 0
        assert other_route_msgs[0]["content"][0]["image_url"]["url"] == orig

    def test_two_pass_shrink_on_many_images_does_not_evict_original_mappings(self):
        """Regression for review finding: pass-2 chaining must update existing original keys in
        place without storing dead intermediate pass-1 keys, and a single shrink batch larger than
        the default LRU cap must not evict its own entries."""
        from agent.compaction.conversation_compression_image_shrink import (
            apply_cached_image_shrinks,
            record_shrunk_image_replacements,
        )

        agent = SimpleNamespace(provider="nous", base_url="https://inference-api.nousresearch.com/v1", model="google/gemini-4-neon")
        originals = [f"data:image/png;base64,ORIG_{i:02d}_" + "A" * 200 for i in range(20)]
        pass1 = [f"data:image/jpeg;base64,P1_{i:02d}_" + "B" * 100 for i in range(20)]
        pass2 = [f"data:image/jpeg;base64,P2_{i:02d}_" + "C" * 50 for i in range(20)]

        record_shrunk_image_replacements(agent, dict(zip(originals, pass1)))
        assert len(agent._shrunk_image_cache) == 20

        record_shrunk_image_replacements(agent, dict(zip(pass1, pass2)))
        # Chaining updated the 20 original entries in place without creating 20 dead intermediate keys.
        assert len(agent._shrunk_image_cache) == 20

        rebuilt = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in originals]}]
        assert apply_cached_image_shrinks(agent, rebuilt) == 20
        applied = [p["image_url"]["url"] for p in rebuilt[0]["content"]]
        assert applied == pass2

        # A single batch with more images than the default 32-entry cap keeps every image in the batch.
        big_orig = [f"data:image/png;base64,BIG_{i:02d}_" + "X" * 200 for i in range(40)]
        big_shrunk = [f"data:image/jpeg;base64,SM_{i:02d}_" + "Y" * 50 for i in range(40)]
        record_shrunk_image_replacements(agent, dict(zip(big_orig, big_shrunk)), active_urls=big_orig)
        big_rebuilt = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in big_orig]}]
        assert apply_cached_image_shrinks(agent, big_rebuilt) == 40
        assert [p["image_url"]["url"] for p in big_rebuilt[0]["content"]] == big_shrunk

        # Adding 15 new images while those 40 shrunk images are still live in api_messages keeps all 55.
        more_orig = [f"data:image/png;base64,MORE_{i:02d}_" + "M" * 200 for i in range(15)]
        more_shrunk = [f"data:image/jpeg;base64,MS_{i:02d}_" + "N" * 50 for i in range(15)]
        record_shrunk_image_replacements(
            agent,
            dict(zip(more_orig, more_shrunk)),
            active_urls=[*big_shrunk, *more_orig],
        )
        all_55 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in (*big_orig, *more_orig)]}]
        assert apply_cached_image_shrinks(agent, all_55) == 55
        assert [p["image_url"]["url"] for p in all_55[0]["content"]] == [*big_shrunk, *more_shrunk]

    def test_custom_context_engine_select_context_preserves_cached_image_shrinks(self):
        """Regression for review M1: a custom ContextEngine overriding select_context can
        replace api_messages with fresh clones of canonical conversation_messages; cached
        route-scoped image shrinks must still be re-applied before send."""
        import logging
        from agent.context_compressor import ContextCompressor
        from agent.compaction.conversation_compression_image_shrink import record_shrunk_image_replacements
        from agent.turn_request_assembly import assemble_api_request

        class _CloneSelectingEngine(ContextCompressor):
            def select_context(self, request_messages, *, conversation_messages=None, incoming_message=None, budget_tokens=0):
                src = conversation_messages or []
                return [
                    dict(m, content=list(m["content"]) if isinstance(m.get("content"), list) else m.get("content"))
                    for m in src
                ]

        agent = _new_test_agent()
        agent._current_turn_timestamp = 1.0
        agent.context_compressor = _CloneSelectingEngine(model=agent.model)
        orig = "data:image/png;base64," + "P" * 2000
        shrunk = "data:image/jpeg;base64," + "J" * 300
        record_shrunk_image_replacements(agent, {orig: shrunk})

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect this"},
                    {"type": "image_url", "image_url": {"url": orig}},
                ],
            }
        ]
        assembled = assemble_api_request(
            agent,
            messages=messages,
            current_turn_user_idx=0,
            _ext_prefetch_cache={},
            _plugin_user_context=None,
            active_system_prompt="You are helpful.",
            pending_moa_prepared_request=None,
            request_logger=logging.getLogger("test"),
        )
        user_msg = [m for m in assembled.api_messages if m.get("role") == "user"][-1]
        img_part = next(p for p in user_msg["content"] if isinstance(p, dict) and p.get("type") == "image_url")
        assert img_part["image_url"]["url"] == shrunk
        # Canonical messages stays untouched.
        assert messages[0]["content"][1]["image_url"]["url"] == orig

    def test_text_dominated_413_defers_to_compaction_without_degrading_modest_image(self):
        """Regression for review F2: when non-image text alone exceeds the safe cap while
        inline images already fit comfortably below it (e.g. 12 MB text + 1.32 MB PNG vs
        10 MB cap), defer straight to history compaction and keep the original PNG intact."""
        from agent.compaction.conversation_compression_image_shrink import compute_payload_image_target_bytes

        agent = _new_test_agent()
        modest_png = _make_noisy_png_data_url(640, 500, seed=55)
        assert 1_000_000 <= len(modest_png) <= 2_000_000

        prefill = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "T" * 2_000_000}
            for i in range(6)  # ~12 MB of prior text history
        ]
        user_msg = [
            {"type": "text", "text": "describe this screenshot"},
            {"type": "image_url", "image_url": {"url": modest_png}},
        ]
        probe_msgs = [*prefill, {"role": "user", "content": user_msg}]
        assert (
            compute_payload_image_target_bytes(
                probe_msgs,
                total_serialized_bytes=serialized_messages_bytes(probe_msgs),
                error_msg="Request in excess of 10MB. That's too big.",
            )
            is None
        )

        sent_payloads = []

        def _fake_create(**kwargs):
            sent_payloads.append(
                [dict(m, content=list(m["content"]) if isinstance(m.get("content"), list) else m.get("content")) for m in kwargs["messages"]]
            )
            if serialized_messages_bytes(kwargs["messages"]) > 10 * 1024 * 1024:
                raise _make_413()
            return _mock_response(content="Original PNG analyzed cleanly")

        agent.client.chat.completions.create.side_effect = _fake_create
        with (
            patch.object(
                agent,
                "_compress_context",
                side_effect=lambda msgs, *a, **kw: ([{"role": "user", "content": "summary"}, msgs[-1]], "prompt"),
            ) as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(user_msg, conversation_history=prefill)

        mock_compress.assert_called_once()
        assert result["completed"] is True
        # Call 1: 413 -> compact (no doomed image-shrink retry). Call 2: succeeds with original PNG.
        assert len(sent_payloads) == 2
        retried_user = [m for m in sent_payloads[1] if m.get("role") == "user"][-1]
        img_part = next(p for p in retried_user["content"] if isinstance(p, dict) and p.get("type") == "image_url")
        assert img_part["image_url"]["url"] == modest_png
        assert not getattr(agent, "_shrunk_image_cache", None)

    @pytest.mark.parametrize(
        "cap_mib,text_kib,width,height",
        [
            (1, 800, 360, 280),   # text > 70% safety margin, PNG ~400 KiB
            (2, 1850, 300, 240),  # PNG < 15% of body
            (1, 900, 200, 240),   # PNG < 256 KiB small-image floor
            (1, 960, 160, 180),   # PNG < 128 KiB per-image floor
        ],
    )
    def test_text_above_70pct_margin_but_below_cap_still_shrinks_image(self, cap_mib, text_kib, width, height):
        """A PNG that pushes a turn over a declared body cap still shrinks to JPEG even when
        text exceeds the 70% margin or the PNG sits below the 15%, 256 KiB, or 128 KiB floors."""
        agent = _new_test_agent()
        png = _make_noisy_png_data_url(width, height, seed=77)
        cap = cap_mib * 1024 * 1024
        rejection = f"Request in excess of {cap_mib}MB. That's too big."
        user_msg = [
            {"type": "text", "text": "X" * (text_kib * 1024)},
            {"type": "image_url", "image_url": {"url": png}},
        ]
        sent_sizes = []

        def _fake_create(**kwargs):
            size = serialized_messages_bytes(kwargs["messages"])
            sent_sizes.append(size)
            if size > cap:
                raise _make_413(rejection)
            return _mock_response(content="Recovered by shrinking PNG below cap")

        agent.client.chat.completions.create.side_effect = _fake_create
        with (
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(user_msg, conversation_history=[])

        assert result["completed"] is True, sent_sizes
        assert mock_compress.call_count == 0
        assert len(sent_sizes) == 2
        assert sent_sizes[0] > cap
        assert sent_sizes[1] < cap

    def test_two_pass_shrink_then_bounded_fallthrough_to_compression(self):
        """If 413 persists after two image-shrink passes, recovery stops shrinking
        and falls through to history compression instead of looping."""
        agent = _new_test_agent()
        img = _make_noisy_png_data_url(1200, 900, seed=99)
        calls = {"n": 0}

        def _fake_create(**kwargs):
            calls["n"] += 1
            if calls["n"] <= 3:
                raise _make_413("413 Request Entity Too Large")
            return _mock_response(content="Recovered after shrink + compress")

        agent.client.chat.completions.create.side_effect = _fake_create
        prefill = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "history " * 2000}
            for i in range(6)
        ]
        user_msg = [
            {"type": "text", "text": "check this"},
            {"type": "image_url", "image_url": {"url": img}},
        ]

        with (
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            mock_compress.return_value = ([{"role": "user", "content": "short summary"}], "prompt")
            result = agent.run_conversation(user_msg, conversation_history=prefill)

        mock_compress.assert_called_once()
        assert result["completed"] is True
        assert result["final_response"] == "Recovered after shrink + compress"

    def test_hybrid_large_image_plus_large_history_shrinks_then_compresses_against_wire_bytes(self):
        """Regression for the hybrid case: a 6 MB PNG (over a 5 MB declared cap) AND 5 MB of prior
        text history. After image shrink reduces the wire copy of the image under 5 MB while
        canonical ``messages`` keeps the original copy-on-write, recovery must NOT falsely treat
        the canonical 6 MB image as exceeding the 5 MB cap, must compress the 5 MB text history,
        score progress in wire-equivalent bytes, and succeed on the rebuilt turn using the cached
        shrunk image."""
        agent = _new_test_agent()
        big_png = _make_noisy_png_data_url(1600, 1000, seed=42)
        assert len(big_png) > 5 * 1024 * 1024

        sent_bytes = []

        def _fake_create(**kwargs):
            body_bytes = serialized_messages_bytes(kwargs["messages"])
            sent_bytes.append(body_bytes)
            if body_bytes > 5 * 1024 * 1024:
                raise _make_413("413 Request Entity Too Large: exceeds 5MB limit")
            return _mock_response(content="Hybrid recovered cleanly")

        agent.client.chat.completions.create.side_effect = _fake_create
        prefill = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": "H" * 900_000}
            for i in range(6)  # ~5.4 MB of prior text history
        ]
        user_msg = [
            {"type": "text", "text": "analyze this image with history"},
            {"type": "image_url", "image_url": {"url": big_png}},
        ]

        def _compress_keep_user_turn(msgs, *_a, **_k):
            return [{"role": "user", "content": "short summary"}, msgs[-1]], "prompt"

        with (
            patch.object(agent, "_compress_context", side_effect=_compress_keep_user_turn) as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(user_msg, conversation_history=prefill)

        mock_compress.assert_called_once()
        assert result["completed"] is True
        assert result["final_response"] == "Hybrid recovered cleanly"
        assert sent_bytes[0] > 10 * 1024 * 1024
        assert sent_bytes[-1] < 5 * 1024 * 1024


class Test413ByteProgressAndNoSessionWipe:
    def test_single_user_turn_over_declared_limit_fails_fast_without_compress_or_auto_reset(self):
        """A single unshrinkable 11 MB user text turn against a 10 MB cap cannot be
        fixed by compressing older turns — skip compression and do NOT set
        compression_exhausted (which would auto-reset a healthy session)."""
        agent = _new_test_agent()
        agent.client.chat.completions.create.side_effect = _make_413()
        prefill = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
        ]

        with (
            patch.object(agent, "_compress_context") as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("X" * (11 * 1024 * 1024), conversation_history=prefill)

        mock_compress.assert_not_called()
        assert result["failed"] is True
        assert not result.get("compression_exhausted")
        assert result["failure_reason"] == FailoverReason.payload_too_large.value

    def test_small_compaction_that_crosses_declared_cap_retries(self):
        """Regression for review F1/M1: a borderline 413 where compaction trims <5% yet brings
        the request under the declared byte cap must retry instead of failing or resetting."""
        agent = _new_test_agent()
        cap = 1024 * 1024
        sent = []

        def _reply(**kwargs):
            sent.append(serialized_messages_bytes(kwargs["messages"]))
            if sent[-1] > cap:
                raise _make_413("Request body exceeds 1 MiB")
            return _mock_response(content="Recovered below cap")

        agent.client.chat.completions.create.side_effect = _reply
        history = [{"role": "user", "content": "old"}, {"role": "assistant", "content": "A" * 32_000}]
        with (
            patch.object(agent, "_compress_context", side_effect=lambda msgs, *a, **kw: ([msgs[-1]], "prompt")),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("X" * 1_030_000, conversation_history=history)

        assert result["completed"] is True, sent
        assert result["final_response"] == "Recovered below cap"
        assert len(sent) == 2 and sent[0] > cap >= sent[1] > sent[0] * 0.95

    def test_message_count_drop_without_byte_drop_does_not_loop_or_wipe_session(self):
        """Regression: dropping 19 tiny prior messages while an unshrinkable current
        user payload keeps total bytes at 99% must NOT count as byte progress, must
        NOT loop compression 3 times, and must NOT set compression_exhausted."""
        agent = _new_test_agent()
        agent.client.chat.completions.create.side_effect = _make_413("413 Request Entity Too Large")
        prefill = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"short {i}"}
            for i in range(18)
        ]
        huge_user_text = "P" * 500_000

        def _drop_old_keep_huge(msgs, *_a, **_k):
            return [msgs[-1]], "prompt"

        with (
            patch.object(agent, "_compress_context", side_effect=_drop_old_keep_huge) as mock_compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation(huge_user_text, conversation_history=prefill)

        # Must stop after the first non-shrinking pass instead of looping 3 times.
        assert mock_compress.call_count == 1
        assert result["failed"] is True
        assert not result.get("compression_exhausted")
        assert result["failure_reason"] == FailoverReason.payload_too_large.value

    def test_bloated_multi_turn_history_still_sets_compression_exhausted(self):
        """Control: when accumulated history (not the tiny current user message)
        causes an unrecoverable 413, compression_exhausted stays True."""
        agent = SimpleNamespace(
            model="test/model",
            log_prefix="",
            _flush_status_buffer=lambda: None,
            _vprint=lambda *a, **k: None,
            _buffer_diagnostic_status=lambda *a, **k: None,
            _persist_session=lambda *a, **k: None,
            _compress_context=lambda msgs, *_a, **_k: (msgs, "sys"),
            _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
            tools=None, _interrupt_requested=False, context_compressor=None,
        )
        msgs = [
            {"role": "user", "content": "H" * 200_000},
            {"role": "assistant", "content": "A" * 200_000},
            {"role": "user", "content": "continue"},
        ]
        st = _Recovery(
            agent=agent,
            api_messages=list(msgs),
            system_message="sys",
            effective_task_id="t",
            api_call_count=1,
            max_compression_attempts=3,
            messages=list(msgs),
            active_system_prompt="sys",
            conversation_history=[],
            approx_tokens=100_000,
            compression_attempts=0,
        )
        verdict = _recover_payload_too_large(st, TurnRetryState(), "413 Request Entity Too Large")
        assert verdict.action == "return"
        assert verdict.result["failed"] is True
        assert verdict.result.get("compression_exhausted") is True
