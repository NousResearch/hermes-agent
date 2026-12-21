"""``pre_api_request``'s ``request`` keeps the request's settings when the payload truncates, and the
API-call log line carries the wire effort.

Hermes caps hook payloads (``HERMES_PLUGIN_PAYLOAD_MAX_CHARS``) and replaces an oversized one with
``{_truncated, original_type, preview}``. ``messages`` is the body's second key and the settings
trail it, so the preview of any large request never shows ``reasoning_effort``/``service_tier`` —
a metrics plugin recording the per-call effort got "unknown" for every long session.

Contract under test:

- An intact payload is unchanged (no ``settings`` key added).
- A truncated payload carries ``settings``: every non-prompt body key, sanitized, no ``messages``.
- Settings redact sensitive keys like the body does.
- ``effort_wire_field`` is ``session_effort_wire`` for the agent's resolved effort, ``-`` otherwise,
  and the API-call log line includes it.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent.api_request_hooks import ApiRequestHooksMixin
from agent.turn_usage import effort_wire_field


def _big_body(**extra):
    return {
        "model": "glm-5.4",
        "messages": [{"role": "user", "content": "x" * 2000} for _ in range(60)],
        "tools": [{"type": "function", "function": {"name": f"t{i}", "description": "d" * 500,
                                                     "parameters": {"type": "object"}}} for i in range(40)],
        "reasoning_effort": "medium",
        "service_tier": "priority",
        "extra_body": {"thinking": {"type": "enabled"}},
        "prompt_cache_key": "abc123",
        "timeout": 30,
        **extra,
    }


def _payload(api_kwargs):
    return ApiRequestHooksMixin._api_request_payload_for_hook(ApiRequestHooksMixin, api_kwargs)


def test_intact_payload_is_unchanged():
    payload = _payload({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": "low", "timeout": 5})
    assert payload == {"method": "POST", "body": {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                                  "reasoning_effort": "low"}}


def test_truncated_payload_carries_settings(monkeypatch):
    monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "20000")
    payload = _payload(_big_body())
    assert payload["_truncated"] is True
    assert "reasoning_effort" not in payload["preview"]  # the bug: the preview never reaches it
    settings = payload["settings"]
    assert settings["model"] == "glm-5.4"
    assert settings["reasoning_effort"] == "medium"
    assert settings["service_tier"] == "priority"
    assert settings["extra_body"] == {"thinking": {"type": "enabled"}}
    assert settings["prompt_cache_key"] == "abc123"
    assert not {"messages", "tools", "timeout"} & settings.keys()


def test_truncated_settings_redact_sensitive_keys(monkeypatch):
    monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "20000")
    payload = _payload(_big_body(api_key="sk-secret", nested={"api_key": "sk-nested"}))
    settings = payload["settings"]
    assert settings["api_key"] == "<redacted>"
    assert settings["nested"]["api_key"] == "<redacted>"


@pytest.mark.parametrize(
    "agent, expected",
    [
        (SimpleNamespace(reasoning_config={"enabled": True, "effort": "medium"}, provider="zai",
                         model="glm-5.4", api_mode="chat_completions",
                         base_url="https://api.z.ai/api/coding/paas/v4"), "medium"),
        (SimpleNamespace(reasoning_config={"enabled": True, "effort": "high"}, provider="openai",
                         model="gpt-5.1", api_mode="chat_completions", base_url=None), "high"),
        (SimpleNamespace(reasoning_config={"enabled": True, "effort": "none"}, provider="openai",
                         model="gpt-5.1", api_mode="chat_completions", base_url=None), "-"),
        (SimpleNamespace(reasoning_config=None, provider="openai", model="gpt-5.1",
                         api_mode="chat_completions", base_url=None), "-"),
        (SimpleNamespace(reasoning_config=object(), provider=None, model=None, api_mode=None,
                         base_url=None), "-"),
    ],
)
def test_effort_wire_field(agent, expected):
    assert effort_wire_field(agent) == expected


def test_api_call_log_line_carries_wire_effort(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("", encoding="utf-8")
    from agent import turn_usage
    from run_agent import AIAgent

    a = AIAgent(api_key="k", base_url="https://api.z.ai/api/coding/paas/v4", provider="zai",
                api_mode="chat_completions", model="glm-5.4", session_id="t", platform="cli",
                quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                enabled_toolsets=["file"], reasoning_config={"enabled": True, "effort": "medium"})
    try:
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12,
                                prompt_tokens_details=None, completion_tokens_details=None)
        resp = SimpleNamespace(usage=usage, id=None, provider=None, model="glm-5.4")
        with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
            turn_usage.record_response_usage(a, resp, messages=[{"role": "user", "content": "hi"}],
                                             api_call_count=1, api_duration=0.1,
                                             compression_attempts=0, max_compression_attempts=3)
    finally:
        a.close()
    line = next(r.getMessage() for r in caplog.records if "API call #1:" in r.getMessage())
    assert "effort=medium" in line
