"""Invariants for the native-embed history budgets (#112095).

A native ``vision_analyze`` result is re-sent on every later API call, so (1) a delegated subagent
may not embed the same image without limit and (2) the per-embed byte budget must follow
``vision.embed_target_bytes`` instead of a hardcoded 256 KB.
"""
from __future__ import annotations

import asyncio
import json
import random

import pytest

from agent.delegation_context import delegated_child_context
from hermes_cli.config import get_config_path
from hermes_constants import hermes_home_key
from tools import vision_tools_history_budget as budget
from tools.vision_tools import _vision_analyze_native

PIL = pytest.importorskip("PIL.Image")


@pytest.fixture(autouse=True)
def _fresh_counters():
    with budget._repeat_lock:
        budget._repeat_counts.clear()
    yield
    with budget._repeat_lock:
        budget._repeat_counts.clear()


def _write_config(text: str) -> None:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _png(path, size=(16, 16), noisy=False):
    img = PIL.new("RGB", size, (200, 40, 40))
    if noisy:
        rnd = random.Random(7)
        img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
                     for _ in range(size[0] * size[1])])
    img.save(path)
    return str(path)


def _load(image, region=None):
    return asyncio.run(_vision_analyze_native(image, "q", region=region))


def _embedded(result) -> bool:
    return isinstance(result, dict) and result.get("_multimodal") is True


def _embed_len(result) -> int:
    return len(next(p["image_url"]["url"] for p in result["content"] if p.get("type") == "image_url"))


class TestRepeatCap:
    def test_delegated_subagent_is_refused_after_three_loads_of_one_image(self, tmp_path):
        """Full loads and region crops of the same file share one counter; the refusal names the
        knob and tells the model to answer from what it already has (no fourth embed)."""
        shot = _png(tmp_path / "shot.png")
        with delegated_child_context("child-session"):
            assert _embedded(_load(shot))
            assert _embedded(_load(shot, region=[0, 0, 8, 8]))
            assert _embedded(_load(shot))
            refused = _load(shot, region=[4, 4, 12, 12])
            other = _load(_png(tmp_path / "other.png"))
        assert isinstance(refused, str)
        payload = json.loads(refused)
        assert payload["success"] is False
        assert "already been loaded" in payload["error"] and "max_calls_per_image" in payload["error"]
        assert _embedded(other), "a different image in the same session is not affected"

    def test_parallel_batch_on_one_image_cannot_overshoot_the_cap(self, tmp_path):
        """The executor runs a tool batch concurrently: 6 simultaneous loads of one image with cap 3
        must yield exactly 3 embeds — the slot is reserved atomically, not check-then-record."""
        import contextvars
        import threading

        shot = _png(tmp_path / "shot.png")
        results = [None] * 6

        def one(i):
            results[i] = _embedded(asyncio.run(_vision_analyze_native(shot, "q")))

        with delegated_child_context("child-parallel"):
            threads = [threading.Thread(target=contextvars.copy_context().run, args=(one, i)) for i in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        assert sum(results) == 3
        assert budget._repeat_counts[(hermes_home_key(), "child-parallel", budget._image_key(shot))] == 3

    def test_failed_embed_releases_its_reserved_slot(self, tmp_path):
        """A refused/failed load (missing file) must not burn one of the three slots."""
        shot = _png(tmp_path / "shot.png")
        with delegated_child_context("child-release"):
            for _ in range(3):
                assert json.loads(_load(str(tmp_path / "missing.png")))["success"] is False
            assert all(_embedded(_load(shot)) for _ in range(3))
        assert (
            hermes_home_key(),
            "child-release",
            budget._image_key(str(tmp_path / "missing.png")),
        ) not in budget._repeat_counts

    def test_main_agent_is_unlimited_unless_configured(self, tmp_path):
        shot = _png(tmp_path / "shot.png")
        assert all(_embedded(_load(shot)) for _ in range(5))

        _write_config("vision:\n  max_calls_per_image: 1\n")
        with budget._repeat_lock:
            budget._repeat_counts.clear()
        assert _embedded(_load(shot))
        assert json.loads(_load(shot))["success"] is False


class TestEmbedTargetBytes:
    def test_native_embed_follows_configured_budget(self, tmp_path):
        """A 400x400 noisy PNG (~160 KB base64) rides under the 256 KB default untouched, and is
        shrunk once ``vision.embed_target_bytes`` drops to 64 KiB."""
        dense = _png(tmp_path / "dense.png", size=(400, 400), noisy=True)
        default_len = _embed_len(_load(dense))
        assert 65536 < default_len <= budget._DEFAULT_EMBED_TARGET_BYTES

        _write_config("vision:\n  embed_target_bytes: 65536\n")
        assert _embed_len(_load(dense)) <= 65536

    @pytest.mark.parametrize("raw, expected", [
        ("not-a-number", budget._DEFAULT_EMBED_TARGET_BYTES),
        ("true", budget._DEFAULT_EMBED_TARGET_BYTES),
        ("1", budget._MIN_EMBED_TARGET_BYTES),
        (str(64 * 1024 * 1024), budget._MAX_EMBED_TARGET_BYTES),
    ])
    def test_bad_or_extreme_values_are_clamped_to_the_safe_range(self, raw, expected):
        _write_config(f"vision:\n  embed_target_bytes: {raw}\n")
        assert budget.resolve_embed_target_bytes() == expected


class TestNativeTurnDedupe:
    """An image the surface already attached natively to the active user turn must not be embedded
    a second time by ``vision_analyze`` in the same request (#76411)."""

    def test_same_image_in_active_turn_returns_text_not_a_second_embed(self, tmp_path):
        from agent.image_routing import build_native_content_parts
        same, other = _png(tmp_path / "same.png"), _png(tmp_path / "other.png", noisy=True)
        parts, skipped = build_native_content_parts("look", [same])
        assert not skipped
        from gateway.session_ingress_media import capture_native_media, short_media_path
        from pathlib import Path
        retained = Path(capture_native_media([Path(same)])[0]["path"])
        from agent.image_replay import shorten_attachment_notes
        quoted = Path(capture_native_media([Path(other)])[0]["path"])
        caption = f"Repeat:\n[Image attached at: {quoted}]\n```\n[Image attached at: example.png]\n```"
        native, _ = build_native_content_parts(caption, [str(retained)])
        row = {"role": "user", "content": native}
        shorten_attachment_notes([row])
        assert row["content"][0]["text"] == f"{caption}\n\n[Image attached at: {short_media_path(retained) or retained}]"
        with budget.native_turn_images(native):
            assert not _embedded(_load(str(short_media_path(retained) or retained)))
            assert _embedded(_load(str(short_media_path(quoted) or quoted)))
        with budget.native_turn_images(parts):
            result = _load(same)
            assert not _embedded(result)
            assert json.loads(result)["already_in_context"] is True
            # New detail (a crop) and a different file still embed.
            assert _embedded(_load(same, region=[0, 0, 8, 8]))
            assert _embedded(_load(other))

    def test_run_conversation_scopes_the_turn_for_the_tool_loop(self, tmp_path, monkeypatch):
        """Production wiring: ``run_conversation`` with a native-parts user message; the model
        calls ``vision_analyze`` on the attached path from the tool loop and gets the text
        result, not a second embed. After the turn the scope is gone and the image embeds again."""
        from types import SimpleNamespace

        from agent.image_routing import build_native_content_parts
        from run_agent import AIAgent
        from tools import vision_tools

        same = _png(tmp_path / "same.png")
        parts, skipped = build_native_content_parts("look", [same])
        assert not skipped
        tool_results = []

        def _tool_call_turn():
            call = SimpleNamespace(id="call_1", type="function", function=SimpleNamespace(
                name="vision_analyze", arguments=json.dumps({"image_url": same, "question": "q"})))
            msg = SimpleNamespace(content=None, reasoning=None, tool_calls=[call])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], usage=None)

        def _final_turn():
            msg = SimpleNamespace(content="done", reasoning=None, tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

        class _Completions:
            calls = 0

            def create(self, **kwargs):
                self.calls += 1
                return _tool_call_turn() if self.calls == 1 else _final_turn()

        def _dispatch(name, args, task_id=None, **kwargs):
            assert name == "vision_analyze"
            result = asyncio.run(
                vision_tools._handle_vision_analyze(args, task_id=task_id))
            tool_results.append(result)
            return result

        monkeypatch.setattr("agent.process_bootstrap.OpenAI",
                            lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=_Completions())))
        monkeypatch.setattr("tools.schemas.get_tool_definitions",
                            lambda *a, **kw: [{"function": {"name": "vision_analyze"}}])
        monkeypatch.setattr("tools.calls.handle_function_call", _dispatch)
        monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)

        agent = AIAgent(model="test-model", api_key="test-key", base_url="http://localhost:8080/v1",
                        platform="cli", max_iterations=3, quiet_mode=True, skip_memory=True)
        agent._disable_streaming = True
        result = agent.run_conversation(parts)

        assert result["final_response"].startswith("done")
        assert len(tool_results) == 1
        assert not _embedded(tool_results[0])
        assert json.loads(tool_results[0])["already_in_context"] is True
        # The scope ended with the turn: a later load (after compression) embeds again.
        assert _embedded(asyncio.run(_vision_analyze_native(same, "q")))


def test_repeat_budget_isolated_across_two_hermes_homes(tmp_path, monkeypatch):
    """Two profiles sharing a session_id and image path keep independent repeat counters (A -> B -> A)."""
    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
    from agent.runtime_scope import bind_profile_scope
    from tools.vision_tools_history_budget import release_embed_key, reserve_embed

    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"
    home_a.mkdir()
    home_b.mkdir()
    (home_a / "config.yaml").write_text("vision:\n  max_calls_per_image: 1\n", encoding="utf-8")
    (home_b / "config.yaml").write_text("vision:\n  max_calls_per_image: 1\n", encoding="utf-8")
    shared_img = str(tmp_path / "shared.png")
    (tmp_path / "shared.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
    monkeypatch.setenv("HERMES_SESSION_ID", "shared-session-42")

    with bind_profile_scope(home_a):
        refusal_a1, _ = reserve_embed(shared_img)
        refusal_a2, _ = reserve_embed(shared_img)
        assert refusal_a1 is None
        assert refusal_a2 is not None

    with bind_profile_scope(home_b):
        refusal_b1, key_b1 = reserve_embed(shared_img)
        refusal_b2, _ = reserve_embed(shared_img)
        assert refusal_b1 is None and key_b1 is not None
        assert refusal_b2 is not None
        release_embed_key(key_b1)

    with bind_profile_scope(home_a):
        # Releasing home_b's key must never decrement home_a's counter
        refusal_a3, _ = reserve_embed(shared_img)
        assert refusal_a3 is not None


def test_file_uri_single_unquote_and_nt_namespace_safety(tmp_path):
    """file:// URIs decode percent-escapes once (%2520 -> %20) and preserve NT-namespace paths without resolve()."""
    from pathlib import Path
    from unittest.mock import patch
    from tools.vision_tools_native_fast_path import _parse_file_uri

    literal_pct = tmp_path / "report%20v1.mp4"
    literal_pct.write_bytes(b"\x00" * 16)
    uri = f"file://{tmp_path.as_posix()}/report%2520v1.mp4"
    assert _parse_file_uri(uri).endswith("report%20v1.mp4")
    assert budget._file_uri_to_local_path(uri).endswith("report%20v1.mp4")
    assert budget._image_key(uri) == budget._image_key(str(literal_pct))

    resolved_calls: list[str] = []
    orig_resolve = Path.resolve

    def spy_resolve(self, *args, **kwargs):
        resolved_calls.append(str(self))
        return orig_resolve(self, *args, **kwargs)

    with patch.object(Path, "resolve", spy_resolve):
        for nt_uri in (
            r"file://\??\UNC\attacker.example\share\clip.mp4",
            r"file:///\??\UNC\attacker.example\share\clip.mp4",
            r"file:////?/UNC/attacker.example/share/clip.mp4",
            r"file://\\.\pipe\attacker.example.mp4",
        ):
            assert budget._image_key(nt_uri).startswith("nt:")
    assert not any("attacker.example" in p or "pipe" in p.lower() for p in resolved_calls)


def test_image_key_normalizes_url_scheme_and_host_case(monkeypatch):
    """Mixed-case URL scheme/host map to one repeat-cap key while preserving path/query case."""
    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER

    k_upper = budget._image_key("HTTPS://EXAMPLE.COM/Media/Clip.mp4#t=10")
    k_lower = budget._image_key("https://example.com/Media/Clip.mp4")
    k_diff_path = budget._image_key("https://example.com/media/clip.mp4")
    assert k_upper == k_lower == "url:https://example.com/Media/Clip.mp4"
    assert k_diff_path != k_lower

    k_v6_upper = budget._image_key("HTTPS://[2001:DB8::1]:8443/Video.MP4?Token=AbC#frag")
    k_v6_lower = budget._image_key("https://[2001:db8::1]:8443/Video.MP4?Token=AbC")
    assert k_v6_upper == k_v6_lower

    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
    monkeypatch.setenv("HERMES_SESSION_ID", "url-case-cap")
    _write_config("vision:\n  max_calls_per_image: 1\n")
    refusal1, _ = budget.reserve_embed("HTTPS://EXAMPLE.COM/Media/Clip.mp4")
    refusal2, _ = budget.reserve_embed("https://example.com/Media/Clip.mp4")
    assert refusal1 is None
    assert refusal2 is not None


def test_image_payload_is_strictly_image_only_by_default():
    """compaction.media._image_payload defaults to images_only=True so PDFs/audio/video never enter image dedup."""
    from agent.compaction.media import _image_payload

    msg = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMGDATA"}},
            {"type": "document", "mime_type": "application/pdf", "data": "PDFDATA"},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,VIDDATA"}},
            {"type": "audio", "mime_type": "audio/mpeg", "data": "AUDDATA"},
        ],
    }
    assert _image_payload(msg) == ["data:image/png;base64,IMGDATA"]
    assert len(_image_payload(msg, images_only=False)) == 4
