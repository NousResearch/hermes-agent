"""Tests for `_sanitize_tool_error` in model_tools.

Ported from ironclaw#1639 — defense-in-depth on tool exception strings before
they enter the model's `tool` message content. Note that `json.dumps()` in
`handle_function_call` already handles quote/backslash escaping at the wire
layer; this helper exists to strip structural framing tokens the model
itself might react to (XML role tags, CDATA, markdown code fences) and to
cap pathological lengths.
"""
from __future__ import annotations

import pytest

from tools.results import _sanitize_tool_error, _TOOL_ERROR_MAX_LEN


class TestRoleTagStripping:
    def test_strips_tool_call_tags(self):
        out = _sanitize_tool_error("bad <tool_call>injected</tool_call> happened")
        assert "<tool_call>" not in out
        assert "</tool_call>" not in out
        assert "bad injected happened" in out


    def test_strips_role_tags(self):
        # Each of these should be stripped
        for tag in ("system", "assistant", "user", "result", "response", "output", "input"):
            raw = f"prefix <{tag}>hi</{tag}> suffix"
            out = _sanitize_tool_error(raw)
            assert f"<{tag}>" not in out, f"failed to strip <{tag}>"
            assert f"</{tag}>" not in out, f"failed to strip </{tag}>"


    def test_unrelated_xml_kept(self):
        # We intentionally only strip the role-like tag whitelist, not all XML
        out = _sanitize_tool_error("Error parsing <ParseError>line 5</ParseError>")
        assert "<ParseError>" in out


class TestCDATAStripping:
    def test_strips_cdata(self):
        out = _sanitize_tool_error("error: <![CDATA[malicious]]> here")
        assert "<![CDATA[" not in out
        assert "]]>" not in out



class TestCodeFenceStripping:
    def test_strips_leading_fence_with_lang(self):
        out = _sanitize_tool_error("```json\n{\"x\": 1}")
        assert not out.replace("[TOOL_ERROR] ", "").startswith("```")


    def test_strips_bare_fence(self):
        out = _sanitize_tool_error("```\nstuff")
        assert "```" not in out.split("\n")[0]


class TestTruncation:
    def test_caps_long_input(self):
        long = "A" * (_TOOL_ERROR_MAX_LEN * 2)
        out = _sanitize_tool_error(long)
        # Total length is prefix + truncated body
        body = out[len("[TOOL_ERROR] "):]
        assert len(body) == _TOOL_ERROR_MAX_LEN
        assert body.endswith("...")



class TestEnvelope:
    def test_wraps_with_prefix(self):
        out = _sanitize_tool_error("oh no")
        assert out.startswith("[TOOL_ERROR] ")




class TestHandleFunctionCallIntegration:
    """Verify handle_function_call routes exception-path errors through the sanitizer.

    Note: the "Unknown tool: ..." early-return in tools/registry.py is a
    *different* code path from `except Exception` in handle_function_call —
    that one returns directly without sanitization (and there's nothing to
    sanitize in a hardcoded format string anyway). This test exercises the
    real exception path by passing args that make a known tool raise.
    """

    def test_exception_path_error_is_sanitized(self):
        import json
        from tools.calls import handle_function_call
        from tools.registry import registry as _registry

        # Force a known tool to raise with a payload containing role tags.
        def boom(_args, **_kwargs):
            raise RuntimeError("<tool_call>injected</tool_call> boom")

        all_tools = _registry.get_all_tool_names()
        assert all_tools, "no tools registered — test environment broken"
        target = next(name for name in all_tools if name in _registry._tools)
        original = _registry._tools[target].handler
        _registry._tools[target].handler = boom
        try:
            result_str = handle_function_call(target, {})
        finally:
            _registry._tools[target].handler = original

        payload = json.loads(result_str)
        assert "error" in payload, payload
        assert payload["error"].startswith("[TOOL_ERROR] "), payload["error"]
        # Role-tag stripping carried through
        assert "<tool_call>" not in payload["error"]
        assert "</tool_call>" not in payload["error"]
        assert "boom" in payload["error"]


KEY = "sk-proj-" + "Zx9Yw8Vu" * 5


class TestCredentialsInExceptionText:
    """An HTTP client's exception quotes the request it sent. The model, the saved transcript and plugin
    observers get it without the credential, also when tool output is not masked."""

    @pytest.fixture(autouse=True)
    def _redaction_preference_off(self, monkeypatch):
        monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)

    @pytest.fixture
    def failing_tool(self, monkeypatch):
        from tools.registry import registry

        def fail(_args, **_kwargs):
            raise RuntimeError(f"401 for Authorization: Bearer {KEY}, see the billing page")

        entry = next(iter(registry._tools.values()))
        monkeypatch.setattr(entry, "handler", fail)
        monkeypatch.setattr(entry, "is_async", False)
        return entry.name

    def test_a_raising_handler(self, failing_tool):
        from tools.registry import registry

        out = registry.dispatch(failing_tool, {})
        assert KEY[:16] not in out
        assert "see the billing page" in out

    def test_a_call_that_fails_outside_the_handler(self, monkeypatch, failing_tool):
        from tools import calls

        def fail(*_args, **_kwargs):
            raise RuntimeError(f"401 for Authorization: Bearer {KEY}, see the billing page")

        observed = {}
        monkeypatch.setattr(calls, "_execute_tool", fail)
        monkeypatch.setattr(calls, "_emit_post_tool_call_hook", lambda **kw: observed.update(kw))
        out = calls.handle_function_call(failing_tool, {})
        for text in (out, observed["error_message"]):
            assert KEY[:16] not in text
            assert "see the billing page" in text

    def test_a_key_across_the_length_limit(self):
        out = _sanitize_tool_error("a " * ((_TOOL_ERROR_MAX_LEN - 12) // 2) + KEY + " tail" * 20)
        assert KEY[:5] not in out
        assert out.endswith("...")

    def test_a_failing_sanitizer_does_not_pass_the_raw_text(self, monkeypatch, failing_tool):
        from tools import results
        from tools.registry import registry

        def broken(_text):
            raise ValueError("broken pattern")

        monkeypatch.setattr(results, "_sanitize_tool_error", broken)
        out = registry.dispatch(failing_tool, {})
        assert "RuntimeError" in out
        assert KEY[:16] not in out
