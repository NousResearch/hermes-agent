"""The opt-in usage-window route must honor the plan reset and provider veto (#149706)."""

from unittest.mock import MagicMock, patch

import pytest

from agent.credits_tracker import CreditsState
from agent.error_classifier import classify_api_error
from agent.turn_recovery import _fallback_on_usage_window, route_classified_error
from agent.turn_retry_state import TurnRetryState
from agent.usage_gauges import SCOPE_ALL, WindowGauge
from hermes_cli.config import get_config_path

_NOUS_URL = "https://inference-api.nousresearch.com/v1"
_MODEL = "z-ai/glm-5.3-flash"
_RESET_AT = 1_900_000_000


def test_unreadable_config_does_not_enable_usage_window_fallback():
    with patch("hermes_cli.config.load_config_readonly", side_effect=OSError("unreadable")):
        assert _fallback_on_usage_window() is False


@pytest.mark.parametrize(
    ("config", "hook_veto", "switch"),
    [
        pytest.param('fallback: {on_usage_window: "true"}\n', False, True, id="quoted-true"),
        pytest.param('fallback: {on_usage_window: "false"}\n', False, False, id="quoted-false"),
        pytest.param("{}\n", False, False, id="unset"),
        pytest.param("fallback: {on_usage_window: false}\n", False, False, id="disabled"),
        pytest.param("fallback: {on_usage_window: true}\n", False, True, id="enabled"),
        pytest.param("fallback: {on_usage_window: true}\n", True, False, id="hook-veto"),
    ],
)
def test_usage_window_routes_only_by_opt_in(config, hook_veto, switch):
    get_config_path().write_text(config, encoding="utf-8")
    exc = Exception("HTTP 402: Your included Hermes usage for today is used up.")
    exc.status_code = 402
    exc.code = "usage_window_and_credits_exhausted"
    exc.body = {"code": exc.code, "message": "Your included Hermes usage for today is used up."}
    classified = classify_api_error(exc, provider="nous", model=_MODEL, base_url=_NOUS_URL)
    assert classified.error_context["usage_window"]
    if hook_veto:
        classified.error_context["hook_declines_fallback"] = True

    agent = MagicMock(provider="nous")
    agent._fallback_chain = [{"provider": "openai-codex", "model": "gpt-5.5"}]
    agent._fallback_index = 0
    agent._credential_pool = None
    agent._credits_state = CreditsState(
        denominator_kind="usage_window",
        from_header=True,
        gauges=(WindowGauge("daily", SCOPE_ALL, "Daily", 10_000, _RESET_AT * 1000),),
    )
    agent._try_activate_fallback.return_value = True
    with (
        patch("agent.conversation_loop._arm_fallback_restart", return_value="system"),
        patch("agent.conversation_loop._ra") as ra,
    ):
        ra.return_value._pool_may_recover_from_rate_limit.return_value = False
        verdict = route_classified_error(
            agent, exc, classified, TurnRetryState(), error_msg=str(exc), error_context={},
            recovered_with_pool=False, base_url=_NOUS_URL, model=_MODEL, messages=[],
            api_messages=[], system_message="", active_system_prompt="", conversation_history=[],
            retry_count=0, max_retries=3, compression_attempts=0, max_compression_attempts=3,
            api_call_count=1, effective_task_id=None,
        )

    if switch:
        agent._try_activate_fallback.assert_called_once_with(reason=classified.reason, reset_at=_RESET_AT)
        assert verdict.action == "break"
    else:
        agent._try_activate_fallback.assert_not_called()
        assert verdict.action == "fallthrough"
