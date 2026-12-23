"""Accessor properties on the normalized response types that agent code reads off provider_data."""

from agent.transports.types import NormalizedResponse, ToolCall


class TestToolCallBackwardCompat:
    """Test duck-typing properties that let ToolCall pass through code expecting
    the old SimpleNamespace(id, type, function=SimpleNamespace(name, arguments)) shape."""


    def test_getattr_pattern_matches_agent_loop(self):
        """run_agent.py uses getattr(tool_call, 'call_id', None) — verify it works."""
        tc = ToolCall(id="1", name="fn", arguments="{}", provider_data={"call_id": "c1"})
        assert getattr(tc, "call_id", None) == "c1"
        tc_no_pd = ToolCall(id="1", name="fn", arguments="{}")
        assert getattr(tc_no_pd, "call_id", None) is None


    def test_extra_content_getattr_pattern(self):
        """_build_assistant_message uses getattr(tc, 'extra_content', None).

        This is the exact pattern that was broken before the extra_content
        property was added — ToolCall lacked the property so getattr always
        returned None, silently dropping the Gemini thought_signature and
        causing HTTP 400 on subsequent turns (issue #14488).
        """
        ec = {"google": {"thought_signature": "SIG_ABC123"}}
        tc = ToolCall(id="1", name="fn", arguments="{}", provider_data={"extra_content": ec})
        assert getattr(tc, "extra_content", None) == ec

        tc_no_extra = ToolCall(id="1", name="fn", arguments="{}")
        assert getattr(tc_no_extra, "extra_content", None) is None


class TestNormalizedResponseBackwardCompat:
    """Test properties that replaced _nr_to_assistant_message() shim."""

    def test_reasoning_details_from_provider_data(self):
        details = [{"type": "thinking", "thinking": "hmm"}]
        nr = NormalizedResponse(
            content="hi", tool_calls=None, finish_reason="stop",
            provider_data={"reasoning_details": details},
        )
        assert nr.reasoning_details == details
