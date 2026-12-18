"""``pre_model_switch_policy``: a trusted plugin vetoes a model switch before anything changes."""

from __future__ import annotations

import threading

import pytest

from hermes_cli.plugins import get_plugin_manager


@pytest.fixture()
def policy_hook(tmp_path, monkeypatch):
    """Register callbacks on the real plugin manager (the dispatcher, its timeout and fail-closed
    handling all run for real); ``plugins.hook_callback_timeout`` is 1 s in a scratch home."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("plugins:\n  hook_callback_timeout: 1\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    mgr = get_plugin_manager()
    saved = {k: list(v) for k, v in mgr._hooks.items()}
    yield lambda cb: mgr._hooks.setdefault("pre_model_switch_policy", []).append(cb)
    mgr._hooks = saved


def test_model_command_refusal_stops_before_credentials_and_names_the_policy(policy_hook, monkeypatch):
    from hermes_cli import model_switch

    seen: list = []
    policy_hook(lambda **kw: seen.append(kw) or {"action": "block", "message": "project pins gpt-5.4"})
    reached = []
    monkeypatch.setattr(model_switch, "_resolve_switch_credentials", lambda st: reached.append(st))
    result = model_switch.switch_model(
        "anthropic/claude-sonnet-4.6", current_provider="openrouter", current_model="openai/gpt-5.4",
        explicit_provider="openrouter", source="cli")

    assert not result.success and not reached  # refused before credentials, probes or any caller commit
    assert result.error_message == (
        "Model switch to anthropic/claude-sonnet-4.6 via openrouter refused by policy: project pins gpt-5.4")
    assert [{k: v for k, v in kw.items() if k != "telemetry_schema_version"} for kw in seen] == [{"source": "cli", "from_provider": "openrouter", "from_model": "openai/gpt-5.4",
        "to_provider": "openrouter", "to_model": "anthropic/claude-sonnet-4.6", "to_base_url_host": "",
        "is_global": False, "reason": ""}]


def test_timed_out_policy_fails_closed_and_fallback_leaves_the_agent_untouched(policy_hook, tmp_path):
    from agent.chat_completion_helpers import try_activate_fallback
    from run_agent import AIAgent

    release = threading.Event()
    policy_hook(lambda **kw: release.wait(10))
    agent = AIAgent(
        api_key="k", base_url="http://127.0.0.1:9/v1", provider="openai-compat", model="primary-model",
        max_iterations=1, enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
        save_trajectories=False, platform="cli", session_id="s-switch",
        fallback_model=[{"provider": "custom", "model": "fb", "base_url": "http://127.0.0.1:9/v1", "api_key": "k"}],
    )
    shown: list = []
    agent._vprint = lambda text, **kw: shown.append(text)
    try:
        activated = try_activate_fallback(agent)
    finally:
        release.set()

    assert activated is False
    assert (agent.model, agent.provider, agent.base_url) == ("primary-model", "openai-compat", "http://127.0.0.1:9/v1")
    assert len(shown) == 1 and "Fallback skipped: Model switch to fb via custom refused by policy" in shown[0]
    assert "raise plugins.hook_callback_timeout" in shown[0]  # actionable: what to change
