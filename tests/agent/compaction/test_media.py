"""Hypothesis property tests for ``agent.compaction.media`` (no mocks)."""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.media import (
    _MIN_413_PER_IMAGE_BYTES,
    _PAYLOAD_LIMIT_MAX_BYTES,
    _PAYLOAD_LIMIT_MIN_BYTES,
    _content_has_images,
    _image_part_label,
    _replace_part_data_url,
    _retire_stale_tool_result_images,
    _rewrite_data_url_parts,
    _strip_historical_media,
    _tool_content_has_images,
    _water_fill_per_image_budget,
    apply_cached_image_shrinks,
    collect_image_url_replacements,
    has_cached_image_shrinks,
    parse_payload_limit_bytes,
    record_shrunk_image_replacements,
    snapshot_image_urls,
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


class _Route:
    """Plain agent stand-in: the shrink cache reads only these three route attributes."""

    def __init__(self, provider: str, base_url: str, model: str) -> None:
        self.provider = provider
        self.base_url = base_url
        self.model = model


_b64 = st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", min_size=1, max_size=24)


@st.composite
def _data_url_part(draw: st.DrawFn) -> dict[str, Any]:
    payload = draw(_b64)
    shape = draw(st.sampled_from(("openai_dict", "openai_str", "responses", "anthropic")))
    if shape == "anthropic":
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}}
    url = f"data:image/png;base64,{payload}"
    if shape == "openai_str":
        return {"type": "image_url", "image_url": url}
    return {"type": "input_image" if shape == "responses" else "image_url", "image_url": {"url": url}}


@st.composite
def _api_messages(draw: st.DrawFn) -> list[dict[str, Any]]:
    part = st.one_of(
        _data_url_part(),
        st.builds(lambda t: {"type": "text", "text": t}, st.text(max_size=8)),
        st.just({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
    )
    content = st.one_of(st.text(max_size=8), st.lists(part, max_size=4))
    return draw(st.lists(st.builds(lambda c: {"role": "user", "content": c}, content), max_size=6))


def _tag_url(url: str) -> str:
    return url + "-shrunk"  # "-" is outside the base64 alphabet, so no tag collides with an original


@given(msgs=_api_messages())
@settings(max_examples=200)
def test_rewrite_data_url_parts_is_copy_on_write_and_counts_every_data_part(msgs: list[dict[str, Any]]):
    original = copy.deepcopy(msgs)
    contents_before = [m["content"] for m in msgs]
    n_data = len(snapshot_image_urls(msgs))

    replaced = _rewrite_data_url_parts(msgs, lambda part, url: {"type": "text", "text": url})

    assert replaced == n_data
    # The original content lists are never mutated; replaced messages get a new list.
    assert contents_before == [m["content"] for m in original]
    for before, msg in zip(contents_before, msgs):
        assert (msg["content"] is before) == (before == msg["content"])
    assert snapshot_image_urls(msgs) == {}


@given(msgs=_api_messages())
@settings(max_examples=200)
def test_recorded_shrinks_replay_onto_a_fresh_copy_for_the_same_route_only(msgs: list[dict[str, Any]]):
    agent = _Route("Anthropic", "https://API.example.com/", "Claude")
    agent._shrunk_image_cache = OrderedDict()
    fresh = copy.deepcopy(msgs)
    before = snapshot_image_urls(msgs)

    _rewrite_data_url_parts(msgs, lambda part, url: _replace_part_data_url(part, _tag_url(url)))
    replacements = collect_image_url_replacements(before, msgs)
    assert set(replacements) == set(before.values())
    record_shrunk_image_replacements(agent, replacements, active_urls=before.values())
    assert has_cached_image_shrinks(agent) == bool(replacements)

    other_route = _Route("openai", "https://api.example.com", "claude")
    other_route._shrunk_image_cache = agent._shrunk_image_cache
    untouched = copy.deepcopy(fresh)
    assert apply_cached_image_shrinks(other_route, untouched) == 0
    assert untouched == fresh

    # Route keys normalize case and trailing slashes.
    same_route = _Route("anthropic", "https://api.example.com", "claude")
    same_route._shrunk_image_cache = agent._shrunk_image_cache
    replayed = copy.deepcopy(fresh)
    assert apply_cached_image_shrinks(same_route, replayed) == len(before)
    assert snapshot_image_urls(replayed) == snapshot_image_urls(msgs)


@given(
    sizes=st.lists(st.integers(min_value=_PAYLOAD_LIMIT_MIN_BYTES // 1024, max_value=_PAYLOAD_LIMIT_MAX_BYTES // 1024), min_size=1, max_size=3),
    noise=st.lists(st.integers(min_value=0, max_value=63), max_size=2),
)
def test_parse_payload_limit_bytes_picks_smallest_in_range_size(sizes: list[int], noise: list[int]):
    text = " vs ".join([*(f"{n} KiB" for n in sizes), *(f"{n} bytes" for n in noise)])
    assert parse_payload_limit_bytes(f"payload {text} exceeds limit") == min(sizes) * 1024


@given(
    lengths=st.lists(st.integers(min_value=1, max_value=8 * 1024 * 1024), min_size=1, max_size=6),
    total_budget=st.integers(min_value=0, max_value=16 * 1024 * 1024),
)
def test_water_fill_budget_is_a_real_cap_or_none(lengths: list[int], total_budget: int):
    target = _water_fill_per_image_budget(lengths, total_budget)
    if target is not None:
        assert _MIN_413_PER_IMAGE_BYTES <= target < max(lengths)
    elif sum(lengths) > total_budget:
        # No cap only when every image already sits at or under the per-image floor/target.
        assert max(lengths) <= max(_MIN_413_PER_IMAGE_BYTES, total_budget)


@given(host=st.from_regex(r"[a-z]{1,8}\.com", fullmatch=True), scheme=st.sampled_from(("http", "https")), wrap=st.booleans())
def test_image_part_label_keeps_http_handles_and_hides_data_urls(host: str, scheme: str, wrap: bool):
    url = f"{scheme}://{host}/x.png"
    part = {"type": "image_url", "image_url": {"url": url} if wrap else url}
    assert _image_part_label(part) == f"[image: {url}]"
    assert _image_part_label({"type": "image", "url": url}) == f"[image: {url}]"
    data = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"} if wrap else "data:image/png;base64,AAAA"}
    assert _image_part_label(data) == "[image]"
    assert _image_part_label({"type": "image_url", "image_url": {"url": None}, "url": url}) == "[image]"
