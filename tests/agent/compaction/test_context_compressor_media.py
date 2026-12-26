"""Hypothesis property tests for ``agent.compaction.context_compressor_media`` (no mocks)."""

from __future__ import annotations

import copy
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor_media import (
    _content_has_images,
    _retire_stale_tool_result_images,
    _strip_historical_media,
    _tool_content_has_images,
)


def _img_part(tag: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tag}"}}


@st.composite
def _media_transcript(draw: st.DrawFn) -> list[dict[str, Any]]:
    def _row(i: int, kind: str) -> dict[str, Any]:
        return {
            "user_text": {"role": "user", "content": f"u{i}"},
            "user_img": {"role": "user", "content": [{"type": "text", "text": f"u{i}"}, _img_part(f"u{i}")]},
            "assistant": {"role": "assistant", "content": f"a{i}"},
            "tool_text": {"role": "tool", "tool_call_id": f"t{i}", "content": f"ok {i}"},
            "tool_img": {"role": "tool", "tool_call_id": f"t{i}", "content": [{"type": "text", "text": f"t{i}"}, _img_part(f"t{i}")]},
            "tool_envelope": {
                "role": "tool",
                "tool_call_id": f"t{i}",
                "content": {"_multimodal": True, "text_summary": f"shot {i}", "content": [_img_part(f"e{i}")]},
            },
        }[kind]

    kinds = ("user_text", "user_img", "assistant", "tool_text", "tool_img", "tool_envelope")
    return [_row(i, draw(st.sampled_from(kinds))) for i in range(draw(st.integers(min_value=0, max_value=14)))]


@given(msgs=_media_transcript(), data=st.data())
@settings(max_examples=200)
def test_strip_historical_media_pure_idempotent_and_preserves_spared(msgs: list[dict[str, Any]], data: st.DataObject):
    n = len(msgs)
    start = data.draw(st.integers(min_value=0, max_value=n))
    end = data.draw(st.integers(min_value=start, max_value=n))
    spared = range(start, end)
    original = copy.deepcopy(msgs)

    out = _strip_historical_media(msgs, spared=spared)
    # Input is never mutated.
    assert msgs == original
    assert len(out) == n
    # Idempotent: stripping a second time changes nothing.
    assert _strip_historical_media(out, spared=spared) == out
    # Spared rows are never stripped.
    for i in spared:
        assert out[i] == original[i]
    # At most one non-spared tool-result image survives.
    non_spared_tool_imgs = [
        i for i, m in enumerate(out)
        if i not in spared and m.get("role") == "tool" and _tool_content_has_images(m.get("content"))
    ]
    assert len(non_spared_tool_imgs) <= 1


@given(
    msgs=_media_transcript(),
    keep_newest=st.integers(min_value=0, max_value=6),
    data=st.data(),
)
@settings(max_examples=200)
def test_retire_stale_tool_result_images_never_touches_user_and_honors_keep_newest(
    msgs: list[dict[str, Any]], keep_newest: int, data: st.DataObject,
):
    n = len(msgs)
    start = data.draw(st.integers(min_value=0, max_value=n))
    end = data.draw(st.integers(min_value=start, max_value=n))
    spared = range(start, end)

    user_imgs_before = [
        (i, copy.deepcopy(m)) for i, m in enumerate(msgs)
        if m.get("role") == "user" and _content_has_images(m.get("content"))
    ]
    tool_imgs_before = [
        i for i, m in enumerate(msgs)
        if m.get("role") == "tool" and _tool_content_has_images(m.get("content"))
    ]

    pruned = _retire_stale_tool_result_images(msgs, keep_newest=keep_newest, spared=spared)

    # User uploads are never touched.
    for i, before in user_imgs_before:
        assert msgs[i] == before
    # Exact count of rewritten tool rows.
    tool_imgs_after = [
        i for i, m in enumerate(msgs)
        if m.get("role") == "tool" and _tool_content_has_images(m.get("content"))
    ]
    assert pruned == len(tool_imgs_before) - len(tool_imgs_after)
    # Every surviving non-spared tool image is among the newest keep_newest.
    kept_newest = set(tool_imgs_before[-keep_newest:]) if keep_newest > 0 else set()
    for i in tool_imgs_after:
        assert i in kept_newest or i in spared
