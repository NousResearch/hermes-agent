"""Hypothesis property tests for ``agent.compaction.media`` (no mocks)."""

from __future__ import annotations

import contextlib
import copy
import subprocess
import sys
import tempfile
import textwrap
from collections import OrderedDict
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction import context_accounting, media
from agent.compaction.context_accounting import (
    DEFAULT_IMAGE_TOKEN_COST,
    anchored_context_tokens,
    capture_usage_anchor,
    calibrate_from_usage,
    current_image_token_cost,
    image_cost_context,
    learned_image_token_cost,
)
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


# ---------------------------------------------------------------------------
# Per-image token cost (``agent.compaction.context_accounting``, re-exported here): learning, clamping,
# per-turn binding
# ---------------------------------------------------------------------------

_BAND = (context_accounting._MIN_PLAUSIBLE, context_accounting._MAX_PLAUSIBLE)
_MODEL, _BASE_URL = "prop-vision", "http://127.0.0.1:9/v1"


@contextlib.contextmanager
def _fresh_home() -> Iterator[None]:
    """One example = one empty Hermes home: its own cache file and its own learned table."""
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override

    with tempfile.TemporaryDirectory() as home:
        token = set_hermes_home_override(home)
        try:
            yield
        finally:
            context_accounting._LEARNED_BY_HOME.pop(hermes_home_key(), None)
            reset_hermes_home_override(token)


def _image_turn(n: int) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": "look"}, *(_img_part(f"T{i}") for i in range(n))]}


def _priced_image_turn(n_images: int) -> tuple[SimpleNamespace, list[dict[str, Any]], int]:
    history: list[dict[str, Any]] = [{"role": "user", "content": "start"}, {"role": "assistant", "content": "ok"}]
    anchor = capture_usage_anchor(10_000, 5, history)
    history.append(_image_turn(n_images))
    with image_cost_context(0):
        text_only = anchored_context_tokens(history, anchor)
    assert text_only is not None
    return SimpleNamespace(_usage_anchor=anchor, model=_MODEL, base_url=_BASE_URL), history, text_only


def test_media_reexports_the_image_cost_helpers():
    for name in ("DEFAULT_IMAGE_TOKEN_COST", "bind_image_token_cost", "calibrate_from_usage",
                 "current_image_token_cost", "image_cost_context", "learned_image_token_cost"):
        assert getattr(media, name) is getattr(context_accounting, name)


@settings(max_examples=60, deadline=None)
@given(n_images=st.integers(1, 4), per_image=st.integers(-2_000, 60_000), rounding=st.integers(0, 3))
def test_image_cost_learns_only_plausible_residuals(n_images: int, per_image: int, rounding: int):
    agent, history, text_only = _priced_image_turn(n_images)
    with _fresh_home(), image_cost_context(None):
        learned = calibrate_from_usage(agent, history, text_only + n_images * per_image + rounding % n_images)
        if _BAND[0] <= per_image <= _BAND[1]:
            assert learned == per_image  # first observation for this route is taken as is
            assert current_image_token_cost() == per_image  # bound for the rest of the turn
            assert learned_image_token_cost(_MODEL, _BASE_URL) == per_image
        else:
            assert learned is None
            assert current_image_token_cost() == DEFAULT_IMAGE_TOKEN_COST
            assert context_accounting._table() == {}
            assert learned_image_token_cost(_MODEL, _BASE_URL) == DEFAULT_IMAGE_TOKEN_COST


@settings(max_examples=40, deadline=None)
@given(observations=st.lists(st.integers(*_BAND), min_size=1, max_size=6))
def test_image_cost_moving_average_stays_between_observations(observations: list[int]):
    agent, history, text_only = _priced_image_turn(1)
    learned_values = []
    with _fresh_home(), image_cost_context(None):
        for observed in observations:
            learned = calibrate_from_usage(agent, history, text_only + observed)
            assert learned is not None
            learned_values.append(learned)
    for i, learned in enumerate(learned_values):
        seen = observations[: i + 1]
        assert min(seen) <= learned <= max(seen)
        assert _BAND[0] <= learned <= _BAND[1]
        if i:
            prior, observed = learned_values[i - 1], observations[i]
            assert min(prior, observed) <= learned <= max(prior, observed)


@given(costs=st.lists(st.one_of(st.none(), st.integers(0, 40_000)), max_size=5))
def test_image_cost_context_nests_and_restores(costs: list[Any]):
    outer = current_image_token_cost()

    def _enter(rest: list[Any]) -> None:
        if not rest:
            return
        before = current_image_token_cost()
        with image_cost_context(rest[0]):
            assert current_image_token_cost() == (DEFAULT_IMAGE_TOKEN_COST if rest[0] is None else rest[0])
            _enter(rest[1:])
        assert current_image_token_cost() == before

    _enter(costs)
    assert current_image_token_cost() == outer


@settings(max_examples=30, deadline=None)
@given(stored=st.dictionaries(st.text(min_size=1, max_size=8),
                              st.one_of(st.integers(-10, 70_000), st.text(max_size=3), st.booleans(), st.none()),
                              max_size=8))
def test_image_cost_cache_reads_back_only_plausible_entries(stored: dict[str, Any]):
    from utils import atomic_json_write

    with _fresh_home():
        atomic_json_write(context_accounting._cache_path(), stored)
        expected = {k: v for k, v in stored.items() if type(v) is int and _BAND[0] <= v <= _BAND[1]}
        assert context_accounting._read_cache() == expected
        assert context_accounting._table() == expected


def _run_probe(probe: str) -> None:
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(probe)], capture_output=True, text=True,
                            timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_image_cost_reuses_the_old_modules_binding_across_an_update():
    _run_probe("""
        import sys, types
        from contextvars import ContextVar
        old = types.ModuleType("agent.compaction.image_token_cost")
        old._image_cost_var = ContextVar("hermes_image_token_cost", default=None)
        old._LEARNED, old._LOADED, old._LEARNED_BY_HOME = {"m@h": 900}, True, {}
        sys.modules[old.__name__] = old
        old._image_cost_var.set(2_345)
        import agent.compaction.context_accounting as new
        assert new._image_cost_var is old._image_cost_var and new.current_image_token_cost() == 2_345
        assert new._LEARNED is old._LEARNED and new._LOADED is True and new._LEARNED_BY_HOME is old._LEARNED_BY_HOME
        print("ok")
    """)


def test_image_cost_skips_an_unfinished_shim_ahead_of_the_real_old_module():
    """The process holds the real flat module, then reaches the nested old path: its shim is in
    ``sys.modules`` but still empty while it loads the new module, so it must not shadow the flat one."""
    _run_probe("""
        import sys, types
        from contextvars import ContextVar
        flat = types.ModuleType("agent.image_token_cost")
        flat._image_cost_var = ContextVar("hermes_image_token_cost", default=None)
        flat._LEARNED, flat._LOADED, flat._LEARNED_BY_HOME = {"m@h": 4_321}, True, {}
        flat._image_cost_var.set(4_321)
        sys.modules[flat.__name__] = flat
        sys.modules["agent.compaction.image_token_cost"] = types.ModuleType("agent.compaction.image_token_cost")
        import agent.compaction.context_accounting as new
        from agent.model_metadata import estimate_messages_tokens_rough
        assert new._image_cost_var is flat._image_cost_var and new._LEARNED is flat._LEARNED
        assert new._LEARNED_BY_HOME is flat._LEARNED_BY_HOME
        image = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}
        assert new.current_image_token_cost() == 4_321
        assert 4_321 <= estimate_messages_tokens_rough([image]) < 4_321 + new.DEFAULT_IMAGE_TOKEN_COST
        print("ok")
    """)
