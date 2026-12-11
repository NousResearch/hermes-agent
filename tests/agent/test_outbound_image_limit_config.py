"""``vision.outbound_image_limit``: a user-set ceiling on re-sent tool-result images.

Local vision models pay for every resent screenshot in context and prefill rather than in a
provider image cap, so they need a ceiling below the provider-derived one. The setting may only
lower that ceiling, and both outbound passes (chat-completions and the Anthropic wire) honour it.
"""

from __future__ import annotations

import base64

import pytest

import hermes_cli.config as hermes_config
from agent.anthropic_message_convert import _evict_old_screenshots
from agent.context_compressor import evict_stale_outbound_tool_images
from agent.image_eviction_policy import (
    OUTBOUND_IMAGE_HARD_LIMIT,
    OUTBOUND_IMAGE_LIMIT,
    configured_outbound_image_limit,
)

_TINY_PNG = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x10\x00\x00\x00\x10\x08\x06\x00\x00\x00"
).decode() + "A" * 64


def _set_limit(monkeypatch, value) -> None:
    monkeypatch.setattr(hermes_config, "load_config", lambda *a, **k: {"vision": {"outbound_image_limit": value}})


def _chat_history(n: int) -> list[dict]:
    rows: list[dict] = [{"role": "user", "content": "go"}]
    for i in range(n):
        rows.append({"role": "assistant", "content": None,
                     "tool_calls": [{"id": f"c{i}", "type": "function",
                                     "function": {"name": "computer_use", "arguments": "{}"}}]})
        rows.append({"role": "tool", "tool_call_id": f"c{i}", "content": [
            {"type": "text", "text": f"frame {i}"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_TINY_PNG}"}},
        ]})
    return rows


def _wire_history(n: int) -> list[dict]:
    rows: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    for i in range(n):
        rows.append({"role": "assistant", "content": [{"type": "text", "text": "s"}]})
        rows.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _TINY_PNG}},
        ]}]})
    return rows


def _chat_kept(rows: list[dict]) -> list[str]:
    return [m["tool_call_id"] for m in rows if m["role"] == "tool"
            and any(p.get("type") == "image_url" for p in m["content"])]


def _wire_kept(rows: list[dict]) -> list[str]:
    return [b["tool_use_id"] for m in rows if isinstance(m["content"], list) for b in m["content"]
            if b.get("type") == "tool_result" and any(x.get("type") == "image" for x in b["content"])]


@pytest.mark.parametrize("value", [None, 0, "", -4])
def test_unset_zero_or_negative_keeps_the_provider_ceiling(monkeypatch, value):
    _set_limit(monkeypatch, value)
    assert configured_outbound_image_limit(False) is None
    assert configured_outbound_image_limit(True) is None


def test_a_lower_value_is_used_as_is(monkeypatch):
    _set_limit(monkeypatch, 5)
    assert configured_outbound_image_limit(False) == 5
    assert configured_outbound_image_limit(True) == 5


def test_the_setting_can_never_raise_the_provider_ceiling(monkeypatch):
    _set_limit(monkeypatch, 500)
    assert configured_outbound_image_limit(False) == OUTBOUND_IMAGE_LIMIT
    assert configured_outbound_image_limit(True) == OUTBOUND_IMAGE_HARD_LIMIT


def test_a_broken_config_never_breaks_eviction(monkeypatch):
    _set_limit(monkeypatch, "lots")
    assert configured_outbound_image_limit(False) is None

    def boom(*a, **k):
        raise OSError("config unreadable")
    monkeypatch.setattr(hermes_config, "load_config", boom)
    assert configured_outbound_image_limit(False) is None


@pytest.mark.parametrize("limit", [3, 6, 10])
def test_chat_completions_pass_keeps_only_the_newest_frames(monkeypatch, limit):
    rows = _chat_history(15)
    _set_limit(monkeypatch, 0)
    untouched = [dict(m) for m in rows]
    evict_stale_outbound_tool_images(untouched)
    assert len(_chat_kept(untouched)) == 15, "15 small frames are under the default ceiling"

    _set_limit(monkeypatch, limit)
    evict_stale_outbound_tool_images(rows)
    kept = _chat_kept(rows)
    assert 0 < len(kept) <= limit
    assert kept[-1] == "c14", "the newest frame must survive"


@pytest.mark.parametrize("limit", [3, 6, 10])
def test_anthropic_wire_pass_honours_the_same_limit(monkeypatch, limit):
    _set_limit(monkeypatch, limit)
    rows = _wire_history(15)
    _evict_old_screenshots(rows)
    kept = _wire_kept(rows)
    assert 0 < len(kept) <= limit
    assert kept[-1] == "t14"
