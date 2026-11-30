"""Tests for reactive multimodal-tool-content recovery.

Covers the full chain for providers that reject list-type content in
``role: "tool"`` messages (Xiaomi MiMo's 400 "text is not set", etc.):

  1. agent/error_classifier.py: 400 with the right wording classifies as
     ``FailoverReason.multimodal_tool_content_unsupported``.
  2. run_agent._try_strip_image_parts_from_tool_messages downgrades tool
     messages whose ``content`` is a list-with-image to a string text
     summary, in-place, and records the active (provider, model) in
     ``self._no_list_tool_content_models`` so future tool results in this
     session preemptively downgrade.
  3. run_agent._tool_result_content_for_active_model short-circuits to a
     text summary when the (provider, model) is in the cache, even though
     ``_model_supports_vision`` returns True — avoiding a wasted round
     trip on every subsequent screenshot in the session.

The end-to-end retry loop wiring (`conversation_loop.py`) is exercised by
the classifier signal + helper-mutation tests; the integration only adds
a trivial flag-and-continue around the existing pattern used for
``image_too_large`` recovery.

See: https://github.com/NousResearch/hermes-agent/issues/27344
"""

from __future__ import annotations


from agent.error_classifier import FailoverReason, classify_api_error


class _FakeApiError(Exception):
    """Stand-in for an openai.BadRequestError with status_code + body."""

    def __init__(self, status_code: int, message: str, body: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {"error": {"message": message}}
        self.response = None


def _make_agent(provider: str = "xiaomi", model: str = "mimo-v2.5"):
    """Build a bare AIAgent for method-level testing, no provider setup."""
    from run_agent import AIAgent
    agent = object.__new__(AIAgent)
    agent.provider = provider
    agent.model = model
    return agent


# ─── Strip helper ────────────────────────────────────────────────────────────


class TestStripImagePartsHelper:


    def test_tool_message_with_string_content_unchanged(self):
        agent = _make_agent()
        msgs = [
            {"role": "tool", "tool_call_id": "x", "content": "plain string result"},
        ]
        assert agent._try_strip_image_parts_from_tool_messages(msgs) is False
        assert msgs[0]["content"] == "plain string result"

    def test_tool_message_list_without_image_unchanged(self):
        """List content with only text parts is left alone — caller surfaces
        the original error if this turns out to also be rejected."""
        agent = _make_agent()
        msgs = [
            {"role": "tool", "tool_call_id": "x", "content": [
                {"type": "text", "text": "hello"},
            ]},
        ]
        assert agent._try_strip_image_parts_from_tool_messages(msgs) is False



    def test_records_provider_model_in_session_cache(self):
        agent = _make_agent(provider="xiaomi", model="mimo-v2.5")
        msgs = [
            {"role": "tool", "tool_call_id": "x", "content": [
                {"type": "text", "text": "summary"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,X"}},
            ]},
        ]
        agent._try_strip_image_parts_from_tool_messages(msgs)
        assert ("xiaomi", "mimo-v2.5") in agent._no_list_tool_content_models

    def test_only_tool_messages_get_downgraded(self):
        """User / assistant messages with list-type content are out of
        scope — they're handled by the existing image-routing path."""
        agent = _make_agent()
        msgs = [
            {"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,X"}},
            ]},
            {"role": "tool", "tool_call_id": "x", "content": [
                {"type": "text", "text": "summary"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,Y"}},
            ]},
        ]
        agent._try_strip_image_parts_from_tool_messages(msgs)
        # User message untouched.
        assert isinstance(msgs[0]["content"], list)
        assert any(p.get("type") == "image_url" for p in msgs[0]["content"])
        # Tool message downgraded.
        assert isinstance(msgs[1]["content"], str)
        assert "summary" in msgs[1]["content"]



# ─── Short-circuit on cached models ──────────────────────────────────────────


class TestToolResultContentShortCircuit:
    """Once the session has learned that (provider, model) rejects list
    content, ``_tool_result_content_for_active_model`` returns a text
    summary even though ``_model_supports_vision`` reports True.
    """

    def _multimodal_result(self, png_b64: str = "iVBORw0KGgoAAAA"):
        return {
            "_multimodal": True,
            "content": [
                {"type": "text", "text": "capture mode=som 800x600 app=Safari"},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
            ],
            "text_summary": "capture mode=som 800x600 app=Safari",
            "meta": {"mode": "som", "width": 800, "height": 600, "elements": 5,
                     "png_bytes": 1024},
        }

    def test_returns_text_summary_for_xiaomi_proactively(self, monkeypatch):
        """Xiaomi MiMo rejects list-type tool content, so even with an
        empty cache, _tool_result_content_for_active_model should
        proactively downgrade to a text summary."""
        agent = _make_agent(provider="xiaomi", model="mimo-v2.5")
        agent._no_list_tool_content_models = set()  # explicit empty
        monkeypatch.setattr(agent, "_model_supports_vision", lambda: True)
        out = agent._tool_result_content_for_active_model(
            "computer_use", self._multimodal_result()
        )
        # Proactive downgrade: text summary instead of list with images.
        assert isinstance(out, str)
        assert "data:image" not in out
        assert "image_url" not in out





# ─── Classifier ──────────────────────────────────────────────────────────────


class TestRecoveryEndToEndClassification:
    """Lock in that the patterns used by the recovery path classify to
    the right ``FailoverReason``. (The recovery hook in
    ``agent.conversation_loop`` consumes this reason directly.)
    """

    def test_xiaomi_mimo_classifies(self):
        err = _FakeApiError(
            status_code=400,
            message=(
                "Error code: 400 - {'error': {'code': '400', 'message': "
                "'Param Incorrect', 'param': 'text is not set', 'type': ''}}"
            ),
        )
        result = classify_api_error(err, provider="xiaomi", model="mimo-v2.5")
        assert result.reason == FailoverReason.multimodal_tool_content_unsupported
        assert result.retryable is True

    def test_alibaba_variant_classifies(self):
        err = _FakeApiError(
            status_code=400,
            message="tool_call.content must be string",
        )
        result = classify_api_error(err, provider="alibaba", model="qwen3.5-plus")
        assert result.reason == FailoverReason.multimodal_tool_content_unsupported

    def test_opencode_go_422_console_go_classifies(self):
        """Regression test for #104731: Console Go relay HTTP 422 on list-type tool content."""
        err = _FakeApiError(
            status_code=422,
            message=(
                "Error code: 422 - {'error': {'param': 'messages.67.tool.content.str', "
                "'type': 'invalid_request_error', 'message': 'Error from provider (Console Go): "
                "Upstream request failed: [invalid_request_error] Input should be a valid string'}}"
            ),
        )
        result = classify_api_error(err, provider="opencode-go", model="deepseek-v4-flash-vision-exp")
        assert result.reason == FailoverReason.multimodal_tool_content_unsupported
        assert result.retryable is True

    def test_nvidia_nim_serde_tool_content_classifies(self):
        """Regression test for #111231 (bug 2): NVIDIA NIM's Rust gateway rejects
        list-type tool content without naming the field — the serde text names the
        *enum* instead. Verbatim provider wording from the report."""
        err = _FakeApiError(
            status_code=400,
            message=(
                "HTTP 400: Failed to deserialize the JSON body into the target type: "
                "data did not match any variant of untagged enum "
                "ChatCompletionRequestToolMessageContent at line 1 column 1974809"
            ),
        )
        result = classify_api_error(err, provider="nvidia", model="moonshotai/kimi-k3")
        assert result.reason == FailoverReason.multimodal_tool_content_unsupported
        assert result.retryable is True

    def test_nvidia_nim_serde_other_enum_not_misclassified(self):
        """A NIM serde rejection naming a different enum must stay a format error —
        only the tool-message-content enum means list-type tool content."""
        err = _FakeApiError(
            status_code=400,
            message=(
                "HTTP 400: Failed to deserialize the JSON body into the target type: "
                "data did not match any variant of untagged enum ChatCompletionRequestMessage"
            ),
        )
        result = classify_api_error(err, provider="nvidia", model="moonshotai/kimi-k3")
        assert result.reason != FailoverReason.multimodal_tool_content_unsupported

class TestOpenCodeGoProactiveToolResultDowngrade:
    def _multimodal_result(self, png_b64: str = "iVBORw0KGgoAAAA"):
        return {
            "_multimodal": True,
            "content": [
                {"type": "text", "text": "detected 2 objects"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
            ],
            "text_summary": "detected 2 objects",
            "meta": {"png_bytes": 1024},
        }

    def test_returns_text_summary_for_opencode_go_proactively(self, monkeypatch):
        """OpenCode Go rejects list-type tool content, so _tool_result_content_for_active_model
        should proactively downgrade to a text summary (#104731)."""
        agent = _make_agent(provider="opencode-go", model="deepseek-v4-flash-vision-exp")
        agent._no_list_tool_content_models = set()
        monkeypatch.setattr(agent, "_model_supports_vision", lambda: True)
        out = agent._tool_result_content_for_active_model("vision_analyze", self._multimodal_result())
        assert isinstance(out, str)
        assert "data:image" not in out
        assert "image_url" not in out


class TestSpentMultimodalToolContentFallsBack:
    """When ``multimodal_tool_content_unsupported`` (including 422 ``messages.N.tool.content.str``)
    already spent its one-shot recovery attempt without fixing the payload, ``settle_unrecovered_error``
    must trigger fallback immediately instead of retrying the identical request ``max_retries`` times.
    """

    class _Agent:
        log_prefix = ""
        verbose = False
        provider = "custom"
        _fallback_chain = [object()]
        _fallback_index = 0
        _credential_pool = None

        def __init__(self):
            self.activated = []

        def _has_pending_fallback(self):
            return True

        def _try_activate_fallback(self, **kwargs):
            self.activated.append(True)
            return True

        def _summarize_api_error(self, error):
            return str(error)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    def _settle(self, *, retry_attempted: bool):
        from types import SimpleNamespace
        from unittest.mock import patch

        import agent.conversation_loop
        from agent.turn_api_error import settle_unrecovered_error

        agent = self._Agent()
        err = _FakeApiError(
            status_code=422,
            message="Upstream request failed: [invalid_request_error] Input should be a valid string",
            body={
                "error": {
                    "param": "messages.3.tool.content.str",
                    "type": "invalid_request_error",
                    "message": "Upstream request failed: [invalid_request_error] Input should be a valid string",
                }
            },
        )
        retry = SimpleNamespace(
            multimodal_tool_content_retry_attempted=retry_attempted,
            image_shrink_retry_attempted=False,
            provider_stale_refresh_attempted=False,
            primary_recovery_attempted=False,
            restart_with_redirected_messages=False,
        )
        classified = classify_api_error(err, provider="custom", model="strict-model")
        assert classified.reason == FailoverReason.multimodal_tool_content_unsupported
        with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), patch(
            "agent.conversation_loop._arm_fallback_restart", lambda agent, msgs, prompt, retry: prompt
        ), patch("agent.turn_api_error.compute_error_backoff", lambda *a, **k: 0), patch(
            "agent.turn_api_error.interruptible_backoff_sleep", lambda *a, **k: None
        ):
            verdict = settle_unrecovered_error(
                agent,
                api_error=err,
                classified=classified,
                _retry=retry,
                status_code=422,
                error_msg=str(err),
                is_context_length_error=False,
                is_rate_limited=False,
                _is_zai_coding_overload=False,
                _provider="custom",
                _base="https://example.invalid/v1",
                _model="strict-model",
                messages=[],
                api_messages=[],
                api_kwargs={},
                active_system_prompt="",
                conversation_history=None,
                approx_tokens=10,
                retry_count=0,
                max_retries=3,
                compression_attempts=0,
                api_call_count=1,
            )
        return agent, verdict

    def test_spent_multimodal_tool_content_falls_back_instead_of_retrying(self):
        agent, verdict = self._settle(retry_attempted=True)
        assert verdict.action == "break"
        assert agent.activated == [True]

    def test_unspent_multimodal_tool_content_stays_retryable_for_first_recovery(self):
        agent, verdict = self._settle(retry_attempted=False)
        assert verdict.action == "fallthrough"
        assert agent.activated == []
