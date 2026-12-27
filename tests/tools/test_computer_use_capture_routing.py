"""End-to-end regression for #24015 — capture routing via auxiliary.vision.

When ``computer_use(action='capture', mode='som'|'vision')`` returns a
screenshot, ``_capture_response`` previously always returned a
``_multimodal`` envelope. For non-vision main models, or when the user
explicitly configured ``auxiliary.vision`` in ``config.yaml``, that
envelope tripped HTTP 404 / 400 at the provider boundary even though a
perfectly good vision backend was sitting in config waiting to be used.

This file exercises the integrated ``_capture_response`` flow with
deterministic stubs for:

* ``_native_tool_result_images`` (the shared policy decision)
* ``run_async`` (sync->async bridge)
* ``vision_analyze_tool`` (the aux LLM call)
* ``hermes_constants.get_hermes_dir`` (cache path)

…so the full code path is covered without a live cua-driver, a real
auxiliary client, or network access.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

# 8×8 PNG (transparent) — minimal provider-acceptable bytes that decode cleanly.
_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAYAAADED76LAAAADUlEQVR4nG"
    "NgGAUgAAABCAABgukLHQAAAABJRU5ErkJggg=="
)

# 1×1 JPEG — used to verify mime detection works for either stream type.
_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEB"
    "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/"
)


@pytest.fixture
def tmp_cache_dir(tmp_path):
    """Override get_hermes_dir so cache writes land under tmp_path."""
    cache_dir = tmp_path / "cache_vision"
    cache_dir.mkdir()

    def _fake_get(*_args, **_kw):
        return cache_dir

    with patch("hermes_constants.get_hermes_dir", _fake_get):
        yield cache_dir


def _make_capture(
    *,
    png_b64: str = _PNG_B64,
    mode: str = "som",
    elements=None,
    app: str = "Safari",
    window_title: str = "GitHub – Issue #24015",
    width: int = 1280,
    height: int = 800,
):
    from tools.computer_use.backend import CaptureResult, UIElement

    elements = list(elements or [
        UIElement(index=0, role="AXButton", label="Sign in",
                  bounds=(10, 20, 80, 30)),
        UIElement(index=1, role="AXTextField", label="username",
                  bounds=(10, 60, 200, 24)),
    ])
    raw = base64.b64decode(png_b64, validate=False)
    return CaptureResult(
        mode=mode,
        width=width,
        height=height,
        png_b64=png_b64,
        elements=elements,
        app=app,
        window_title=window_title,
        png_bytes_len=len(raw),
    )


@pytest.mark.parametrize("rows, extra", [(40, ""), (40, "x"), (41, "")])
def test_screenshot_preview_recovers_only_when_clipped(tmp_path, monkeypatch, rows, extra):
    from tools.computer_use import tool
    from tools.computer_use.backend import CaptureResult, UIElement

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: False)
    labels = ["A" * 60 + extra, "A" * 60] + [f"choice {i}" for i in range(3, rows + 1)]
    elements = [UIElement(i, "Button", label, (1, i, 9, 9)) for i, label in enumerate(labels, 1)]
    out = tool._capture_response(_make_capture(elements=elements))
    assert out["text_summary"].count("[label cut]") == bool(extra)
    if extra or rows > 40:
        path = out["meta"]["elements_file"]
        assert path in out["text_summary"]
        with open(path, encoding="utf-8-sig") as f:
            assert [e["label"] for e in json.load(f)["elements"]] == labels
    else:
        assert "elements_file" not in out["meta"]
    ax = tool._capture_response(CaptureResult("ax", 100, 100, elements=elements))
    assert "elements_file" not in json.loads(ax)


@pytest.mark.parametrize("route", ["native", "analysis", "vision_unavailable"])
def test_repeated_dense_captures_keep_an_older_recovery_file(tmp_path, monkeypatch, route):
    """Only a result that lost rows writes a file, so repeats cannot push an earlier one out of the bounded cache."""
    from tools.computer_use import tool
    from tools.computer_use.backend import UIElement

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(tool, "_last_screenshot_state", {})
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: route != "native")
    reply = AsyncMock(return_value=json.dumps({"success": route == "analysis", "analysis": "a list"}))
    monkeypatch.setattr("tools.vision_tools.vision_analyze_tool", reply)
    rows = [UIElement(i, "Button", f"choice {i}", (1, i, 9, 9), attributes={"enabled": i != 41}) for i in range(1, 102)]
    older = Path(json.loads(tool._capture_response(_make_capture(mode="ax", elements=rows)))["elements_file"])
    results = [tool._capture_response(_make_capture(elements=rows[:41]), session_id="dense") for _ in range(20)]
    texts = [json.loads(r) for r in results if isinstance(r, str)]
    assert all(len(r["elements"]) == 41 and "elements_file" not in r for r in texts)
    images = [r for r in results if isinstance(r, dict)]
    assert bool(images) == (route == "native")
    for r in images:  # the row past the preview, with its state, is in the file the result names
        last = json.loads(Path(r["meta"]["elements_file"]).read_text(encoding="utf-8"))["elements"][-1]
        assert last["label"] == "choice 41" and last["enabled"] is False
    assert older.exists() and len(list(older.parent.glob("elements_*.json"))) == 1 + len(images)


def _stub_aux_analysis(text: str):
    """Return a fake vision_analyze_tool coroutine result (JSON envelope)."""
    return json.dumps({"success": True, "analysis": text})


# ---------------------------------------------------------------------------
# _capture_response: routing OFF (current/native behaviour)
# ---------------------------------------------------------------------------

class TestCaptureResponseDefaultPath:
    """When routing helper says 'native', the existing multimodal envelope wins."""

    def test_som_capture_returns_multimodal_envelope_when_native(self):
        from tools.computer_use import tool as cu_tool

        cap = _make_capture(png_b64=_PNG_B64, mode="som")
        with patch.object(cu_tool, "_should_route_through_aux_vision",
                          return_value=False):
            resp = cu_tool._capture_response(cap)

        assert isinstance(resp, dict)
        assert resp.get("_multimodal") is True
        # Image part must use image/png MIME for a PNG payload.
        image_part = next(
            p for p in resp["content"] if p.get("type") == "image_url"
        )
        url = image_part["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert "vision_analysis" not in resp


# ---------------------------------------------------------------------------
# _capture_response: routing ON (the #24015 fix)
# ---------------------------------------------------------------------------

class TestCaptureResponseRoutedToAuxVision:
    """When routing helper says 'aux', the PNG is pre-analysed and a text
    response is returned with no image_url parts at all."""

    def test_som_capture_returns_text_with_vision_analysis(
        self, tmp_cache_dir,
    ):
        from tools.computer_use import tool as cu_tool

        cap = _make_capture(mode="som")

        captured_calls = {}

        def _fake_run_async(coro):
            captured_calls["called"] = True
            return _stub_aux_analysis(
                "A Safari window showing a GitHub issue page with a 'Sign "
                "in' button and a 'username' text field."
            )

        # vision_analyze_tool is async; force a sync MagicMock so we can
        # assert positional args without dealing with awaitables.
        fake_vat = MagicMock(return_value="<coro>")

        with patch.object(cu_tool, "_should_route_through_aux_vision",
                          return_value=True), \
             patch("tools.context.run_async", side_effect=_fake_run_async), \
             patch("tools.vision_tools.vision_analyze_tool",
                   new_callable=lambda: fake_vat):
            resp = cu_tool._capture_response(cap)

        # Must be a JSON string, NOT a multimodal envelope. This is exactly
        # the contract that prevents #24015's HTTP 404 from firing on the
        # next agent turn.
        assert isinstance(resp, str)
        assert "data:image" not in resp and "image_url" not in resp
        body = json.loads(resp)
        assert body["mode"] == "som"
        assert body["app"] == "Safari"
        assert "Sign in" in body["vision_analysis"]
        assert body["vision_analysis_routed_via"] == "auxiliary.vision"
        # The original AX-only metadata (window title, element index, app)
        # is preserved alongside the new vision analysis so the agent loses
        # no context vs the multimodal path.
        assert body["window_title"] == "GitHub – Issue #24015"
        assert len(body["elements"]) == 2

        assert captured_calls.get("called") is True
        # vision_analyze_tool was invoked with a path under the patched cache
        # and a non-empty prompt.
        args, _kwargs = fake_vat.call_args
        path_arg, prompt_arg = args[0], args[1]
        assert str(tmp_cache_dir) in path_arg
        # AX summary is included so the aux model can ground its description
        # against the same set-of-mark index the agent will see.
        assert "Sign in" in prompt_arg


    def test_invalid_aux_response_degrades_to_text_payload(self, tmp_cache_dir):
        from tools.computer_use import tool as cu_tool

        cap = _make_capture(mode="som")

        def _fake_run_async(_coro):
            return 1234  # not a string at all

        fake_vat = MagicMock(return_value="<coro>")

        with patch.object(cu_tool, "_should_route_through_aux_vision",
                          return_value=True), \
             patch("tools.context.run_async", side_effect=_fake_run_async), \
             patch("tools.vision_tools.vision_analyze_tool",
                   new_callable=lambda: fake_vat):
            resp = cu_tool._capture_response(cap)

        assert isinstance(resp, str)
        body = json.loads(resp)
        assert body.get("vision_unavailable") is True

    def test_provider_failure_is_not_presented_as_an_analysis(self, tmp_cache_dir):
        """#89114: ``analysis`` explains the error when ``success`` is false. Real vision_analyze_tool;
        only the provider call is stubbed."""
        from tools.computer_use import tool as cu_tool

        error = "Error code: 400 - This model does not support image inputs"
        provider = AsyncMock(side_effect=RuntimeError(error))
        with patch.object(cu_tool, "_should_route_through_aux_vision", return_value=True), \
             patch("tools.vision_tools.async_call_llm", provider):
            resp = cu_tool._capture_response(_make_capture(mode="som"))

        provider.assert_awaited()
        body = json.loads(resp)
        assert body.get("vision_unavailable") is True
        assert "vision_analysis" not in body and error not in resp
        assert [e["label"] for e in body["elements"]] == ["Sign in", "username"]

    @pytest.mark.parametrize("details", [[], [{"text": " "}, {"text": "  "}]])
    def test_empty_vision_reply_is_unavailable_and_retried_on_the_same_screen(self, tmp_cache_dir, details):
        """A model that answers with nothing described nothing: no filler text as ``vision_analysis``, and the
        identical next capture is analysed again. Real vision_analyze_tool; only the provider is stubbed."""
        from tools.computer_use import tool as cu_tool

        def reply(text):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

        blank = reply("")
        blank.choices[0].message.reasoning_details = details
        provider = AsyncMock(side_effect=[blank, blank, reply("A sign-in form.")])
        cu_tool._reset_screenshot_dedup()
        try:
            with patch.object(cu_tool, "_should_route_through_aux_vision", return_value=True), \
                 patch("tools.vision_tools.async_call_llm", provider):
                empty, recovered, unchanged = [
                    json.loads(cu_tool._capture_response(_make_capture(mode="som"), session_id="s1")) for _ in range(3)]
        finally:
            cu_tool._reset_screenshot_dedup()

        assert empty.get("vision_unavailable") is True and "vision_analysis" not in empty
        assert recovered["vision_analysis"] == "A sign-in form."
        assert unchanged["screen_unchanged"] is True
        assert provider.await_count == 3


# ---------------------------------------------------------------------------
# _should_route_through_aux_vision: end-to-end with real config plumbing
# ---------------------------------------------------------------------------

class TestRoutingDecisionWiring:
    """Verify _should_route_through_aux_vision wires the right config + helper."""

    def test_helper_decision_exception_is_swallowed(self):
        from tools.computer_use import tool as cu_tool

        with patch("agent.auxiliary_client._read_main_provider",
                   return_value="openrouter"), \
             patch("agent.auxiliary_client._read_main_model",
                   return_value="x"), \
             patch("hermes_cli.config.load_config_readonly", return_value={}), \
             patch("tools.vision_tools._native_tool_result_images",
                   side_effect=ValueError("policy bug")):
            assert cu_tool._should_route_through_aux_vision() is False


def _route(provider, model, cfg, *, catalog, provider_takes_media, veto=False):
    """The capture route through the real shared gate; only the capability lookups underneath are patched."""
    from tools.computer_use import tool as cu_tool
    with patch("agent.auxiliary_client._read_main_provider", return_value=provider), \
         patch("agent.auxiliary_client._read_main_model", return_value=model), \
         patch("hermes_cli.config.load_config_readonly", return_value=cfg), \
         patch("agent.image_routing._lookup_supports_vision", return_value=catalog), \
         patch("tools.vision_tools._supports_media_in_tool_results", return_value=provider_takes_media), \
         patch("tools.vision_tools._profile_rejects_tool_media", return_value=veto):
        return cu_tool._should_route_through_aux_vision()


class TestRouteDecision:
    """True = pre-analyse via auxiliary.vision, False = the multimodal envelope (#115248)."""

    def test_explicit_aux_backend_wins_over_a_vision_main_model(self):
        """#24015: a configured auxiliary.vision backend is the de-facto image route in auto mode."""
        cfg = {"auxiliary": {"vision": {"provider": "openrouter", "model": "google/gemini-2.5-flash"}}}
        assert _route("anthropic", "claude-opus-4-5", cfg, catalog=True, provider_takes_media=True) is True

    def test_vision_main_model_without_aux_backend_stays_native(self):
        assert _route("anthropic", "claude-opus-4-5", {}, catalog=True, provider_takes_media=True) is False

    def test_catalog_text_only_model_on_a_media_provider_goes_to_aux(self):
        """deepseek-v3.2 on OpenRouter: the provider carries tool-result media, the model cannot see. Routing it
        native made the agent backstop swap the screenshot for a 'switch to a vision model' error."""
        assert _route("openrouter", "deepseek/deepseek-v3.2", {}, catalog=False, provider_takes_media=True) is True

    def test_unknown_provider_and_model_fail_closed_to_aux(self):
        assert _route("exotic-provider", "exotic-model", {}, catalog=None, provider_takes_media=False) is True

    def test_image_input_mode_text_keeps_pixels_out(self):
        cfg = {"agent": {"image_input_mode": "text"}}
        assert _route("anthropic", "claude-opus-4-5", cfg, catalog=True, provider_takes_media=True) is True

    def test_image_input_mode_native_keeps_a_catalog_unknown_model_native(self):
        """A proxy alias the catalog does not know: native mode is the user's explicit word for it."""
        cfg = {"agent": {"image_input_mode": "native"}}
        assert _route("anthropic", "my-proxy-claude", cfg, catalog=None, provider_takes_media=True) is False

    def test_profile_veto_routes_a_vision_model_to_aux(self):
        assert _route("xiaomi", "mimo-v2.5", {}, catalog=True, provider_takes_media=False, veto=True) is True


# ---------------------------------------------------------------------------
# _capture_vision: opt-in lossless PNG for standalone screenshot drivers
# ---------------------------------------------------------------------------

def _make_vision_backend(*, has_screenshot: bool = True, discovered: bool = True,
                         supports_png: bool = True):
    from tools.computer_use.cua_backend import CuaDriverBackend

    backend = CuaDriverBackend()
    backend._active_pid = 42
    backend._active_window_id = 7
    backend._session_id = "sess-1"
    backend._session = MagicMock()
    backend._session._has_tool.return_value = has_screenshot
    backend._session.capabilities_discovered = discovered
    backend._session.supports_input_value.return_value = supports_png
    return backend


class TestCaptureVisionLosslessPng:
    """Opt-in ``vision.lossless_passthrough`` for legacy/custom standalone ``screenshot`` tools."""

    def test_default_config_is_false_and_requests_jpeg_q85(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        assert DEFAULT_CONFIG["vision"]["lossless_passthrough"] is False
        backend = _make_vision_backend(supports_png=True)
        backend._session.call_tool.return_value = {
            "data": "", "images": [_JPEG_B64], "image_mime_types": ["image/jpeg"],
            "structuredContent": None, "isError": False,
        }
        with patch("hermes_cli.config.load_config", return_value={}):
            b64, mime, elements, _ = backend._capture_vision()

        assert (b64, mime, elements) == (_JPEG_B64, "image/jpeg", [])
        backend._session.call_tool.assert_called_once_with(
            "screenshot",
            {"window_id": 7, "format": "jpeg", "quality": 85, "session": "sess-1"},
        )

    def test_requests_png_without_quality_when_enabled_and_supported(self):
        backend = _make_vision_backend(supports_png=True)
        backend._session.call_tool.return_value = {
            "data": "", "images": [_PNG_B64], "image_mime_types": ["image/png"],
            "structuredContent": None, "isError": False,
        }
        with patch("hermes_cli.config.load_config", return_value={"vision": {"lossless_passthrough": True}}):
            b64, mime, elements, _ = backend._capture_vision()

        assert (b64, mime, elements) == (_PNG_B64, "image/png", [])
        backend._session.supports_input_value.assert_any_call("screenshot", "format", "png")
        call_name, call_args = backend._session.call_tool.call_args.args
        assert call_name == "screenshot"
        assert call_args == {"window_id": 7, "format": "png", "session": "sess-1"}
        assert "quality" not in call_args

    @pytest.mark.parametrize("bad_value", [False, "true", "false", 1, None])
    def test_false_or_non_boolean_values_keep_jpeg_q85(self, bad_value):
        backend = _make_vision_backend(supports_png=True)
        backend._session.call_tool.return_value = {
            "data": "", "images": [_JPEG_B64], "image_mime_types": ["image/jpeg"],
            "structuredContent": None, "isError": False,
        }
        with patch("hermes_cli.config.load_config", return_value={"vision": {"lossless_passthrough": bad_value}}):
            backend._capture_vision()

        backend._session.call_tool.assert_called_once_with(
            "screenshot",
            {"window_id": 7, "format": "jpeg", "quality": 85, "session": "sess-1"},
        )

    @pytest.mark.parametrize("discovered, supports_png", [(True, False), (False, True), (False, False)])
    def test_falls_back_to_jpeg_when_png_capability_unavailable_or_undiscovered(
        self, discovered, supports_png,
    ):
        backend = _make_vision_backend(discovered=discovered, supports_png=supports_png)
        backend._session.call_tool.return_value = {
            "data": "", "images": [_JPEG_B64], "image_mime_types": ["image/jpeg"],
            "structuredContent": None, "isError": False,
        }
        with patch("hermes_cli.config.load_config", return_value={"vision": {"lossless_passthrough": True}}):
            backend._capture_vision()

        backend._session.call_tool.assert_called_once_with(
            "screenshot",
            {"window_id": 7, "format": "jpeg", "quality": 85, "session": "sess-1"},
        )

    def test_empty_screenshot_still_falls_back_to_get_window_state(self):
        backend = _make_vision_backend(supports_png=True)
        backend._session.call_tool.side_effect = [
            {"data": "", "images": [], "image_mime_types": [], "structuredContent": None, "isError": False},
            {"data": "", "images": [_PNG_B64], "image_mime_types": ["image/png"],
             "structuredContent": {"window_title": "Editor"}, "isError": False},
        ]
        with patch("hermes_cli.config.load_config", return_value={"vision": {"lossless_passthrough": True}}):
            b64, mime, elements, _ = backend._capture_vision()

        assert (b64, mime, elements) == (_PNG_B64, "image/png", [])
        calls = backend._session.call_tool.call_args_list
        assert [c.args[0] for c in calls] == ["screenshot", "get_window_state"]
        assert calls[0].args[1] == {"window_id": 7, "format": "png", "session": "sess-1"}

    @pytest.mark.parametrize(
        "loaded_config, expect_png",
        [
            ({}, False),
            ({"vision": "bad"}, False),
            ({"vision": 123}, False),
            ({"vision": []}, False),
            ({"computer_use": {"lossless_png": True}}, False),
            ({"vision": {"lossless_passthrough": True}}, True),
            ({"vision": {"lossless_passthrough": False}}, False),
        ],
    )
    def test_load_config_handles_missing_and_non_dict_vision_config(self, loaded_config, expect_png):
        backend = _make_vision_backend(supports_png=True)
        mime = "image/png" if expect_png else "image/jpeg"
        payload = _PNG_B64 if expect_png else _JPEG_B64
        backend._session.call_tool.return_value = {
            "data": "", "images": [payload], "image_mime_types": [mime],
            "structuredContent": None, "isError": False,
        }
        with patch("hermes_cli.config.load_config", return_value=loaded_config):
            b64, got_mime, elements, _ = backend._capture_vision()

        assert (b64, got_mime, elements) == (payload, mime, [])
        expected_args = (
            {"window_id": 7, "format": "png", "session": "sess-1"}
            if expect_png
            else {"window_id": 7, "format": "jpeg", "quality": 85, "session": "sess-1"}
        )
        backend._session.call_tool.assert_called_once_with("screenshot", expected_args)

    @pytest.mark.parametrize("max_dim, expect_set_config", [(1024, True), (0, False)])
    def test_lossless_png_keeps_max_image_dimension_independent(self, max_dim, expect_set_config):
        from tools.computer_use.cua_backend import CuaDriverBackend

        backend = CuaDriverBackend()
        backend._session_id = "sess-1"
        backend._session = MagicMock()
        backend._session._started = True
        backend._session.call_tool.return_value = {"data": "", "images": [], "isError": False}
        cfg = {
            "vision": {"lossless_passthrough": True},
            "computer_use": {"max_image_dimension": max_dim},
        }
        with patch("hermes_cli.config.load_config", return_value=cfg), \
             patch.object(backend, "set_config") as mock_set_config:
            backend._declare_session()

        if expect_set_config:
            mock_set_config.assert_called_once_with(max_image_dimension=max_dim)
        else:
            mock_set_config.assert_not_called()
