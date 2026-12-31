"""Unit coverage for the background-review aux-model selector + routed digest.

Covers the two behaviors this change adds:
  • _resolve_review_runtime — auto/same-model → not routed (main model, warm
    cache); a configured different model → routed with resolved credentials.
  • _digest_history — compact replay used ONLY on the routed path (recent tail
    verbatim + a digest of older turns), preserving role alternation.

Pure-function / config-driven; no live model calls.
"""
from typing import Any
from unittest.mock import patch

from agent import background_review as br


def _msg(role, content, tool_calls=None):
    m = {"role": role, "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return m


# ---------------------------------------------------------------------------
# _resolve_review_runtime — the aux-model selector
# ---------------------------------------------------------------------------

class _FakeAgent:
    def __init__(self, provider="openai-codex", model="gpt-5.5"):
        self.provider = provider
        self.model = model
        self._credential_pool: Any = None
        self.request_overrides = {}
        self.max_tokens: int | None = None

    def _current_main_runtime(self):
        return {
            "api_key": "parent-key",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "api_mode": "codex_app_server",
        }


def test_routing_auto_inherits_parent_and_downgrades_codex_app_server():
    agent = _FakeAgent()
    cfg = {"auxiliary": {"background_review": {"provider": "auto", "model": ""}}}
    with patch("hermes_cli.config.load_config", return_value=cfg), patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        rt = br._resolve_review_runtime(agent)
    assert rt["routed"] is False
    assert rt["provider"] == "openai-codex"
    assert rt["model"] == "gpt-5.5"
    assert rt["api_mode"] == "codex_responses"  # downgraded so agent-loop tools dispatch


def test_routing_to_different_model_marks_routed_and_resolves_credentials():
    agent = _FakeAgent()
    cfg = {"auxiliary": {"background_review": {
        "provider": "openrouter", "model": "google/gemini-3-flash-preview",
    }}}
    fake_rp = {
        "provider": "openrouter", "api_key": "or-key",
        "base_url": "https://openrouter.ai/api/v1", "api_mode": "chat_completions",
        "credential_pool": "routed-pool",
        "request_overrides": {"extra_body": {"store": False}},
        "max_output_tokens": 2048,
    }
    with patch("hermes_cli.config.load_config", return_value=cfg), patch("hermes_cli.config.load_config_readonly", return_value=cfg), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=fake_rp):
        rt = br._resolve_review_runtime(agent)
    assert rt["routed"] is True
    assert rt["provider"] == "openrouter"
    assert rt["model"] == "google/gemini-3-flash-preview"
    assert rt["api_key"] == "or-key"
    assert rt["credential_pool"] == "routed-pool"
    assert rt["request_overrides"] == {"extra_body": {"store": False}}
    assert rt.get("max_tokens") is None


def test_unrouted_runtime_keeps_parent_pool_and_overrides():
    agent = _FakeAgent()
    agent._credential_pool = "parent-pool"
    agent.request_overrides = {"service_tier": "priority"}
    agent.max_tokens = 4096
    with patch("hermes_cli.config.load_config", return_value={}), patch("hermes_cli.config.load_config_readonly", return_value={}):
        rt = br._resolve_review_runtime(agent)
    assert rt["credential_pool"] == "parent-pool"
    assert rt["request_overrides"] == {"service_tier": "priority"}
    assert rt["max_tokens"] == 4096


def test_routing_same_model_as_parent_is_not_routed():
    agent = _FakeAgent(provider="openrouter", model="anthropic/claude-opus-4.8")
    cfg = {"auxiliary": {"background_review": {
        "provider": "openrouter", "model": "anthropic/claude-opus-4.8",
    }}}
    with patch("hermes_cli.config.load_config", return_value=cfg), patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        rt = br._resolve_review_runtime(agent)
    assert rt["routed"] is False  # same model/provider → keep full-replay path


def test_routing_resolution_failure_falls_back_to_parent():
    agent = _FakeAgent()
    cfg = {"auxiliary": {"background_review": {
        "provider": "openrouter", "model": "google/gemini-3-flash-preview",
    }}}
    with patch("hermes_cli.config.load_config", return_value=cfg), patch("hermes_cli.config.load_config_readonly", return_value=cfg), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider",
               side_effect=RuntimeError("boom")):
        rt = br._resolve_review_runtime(agent)
    assert rt["routed"] is False
    assert rt["provider"] == "openai-codex"


# ---------------------------------------------------------------------------
# _digest_history — routed-path compact replay
# ---------------------------------------------------------------------------

def test_digest_under_tail_returns_full():
    msgs = [_msg("user", "hi"), _msg("assistant", "hello")]
    assert br._digest_history(msgs, tail=24) == msgs


def test_digest_collapses_old_keeps_tail_verbatim():
    msgs = []
    for i in range(60):
        msgs.append(_msg("user", f"u{i} " + "x" * 50))
        msgs.append(_msg("assistant", f"a{i} " + "y" * 50))
    out = br._digest_history(msgs, tail=10)
    # First message is the synthetic digest (user role → alternation preserved).
    assert out[0]["role"] == "user"
    # Recent tail preserved verbatim.
    assert out[-1] == msgs[-1]
    assert len(out) == 11  # 1 digest + 10 tail


def test_digest_keeps_the_correction_not_the_loaded_skill(monkeypatch):
    from collections import OrderedDict
    from types import SimpleNamespace

    from agent.plan_prompt import build_plan_prompt
    from agent.skill_commands import (
        build_skill_invocation_message,
        build_stacked_skill_invocation_message,
        resolve_skill_command_key,
    )
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin
    from hermes_constants import get_hermes_home
    from session_rules import turns
    from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER

    skill = get_hermes_home() / "skills" / "probe" / "preview-report"
    skill.mkdir(parents=True)
    rule = "Always wait for a second reviewer."
    (skill / "SKILL.md").write_text(
        "---\nname: preview-report\ndescription: Preview a report.\n---\n\n" + rule + "\n" + "details " * 60,
        encoding="utf-8",
    )
    other = skill.with_name("release-notes")
    other.mkdir()
    (other / "SKILL.md").write_text("---\nname: release-notes\ndescription: Draft release notes.\n---\nNotes body.", encoding="utf-8")
    key = resolve_skill_command_key("preview-report", interactive=True)
    second = resolve_skill_command_key("release-notes", interactive=True)
    assert key and second
    correction = "A second reviewer is optional for previews."
    expanded = build_skill_invocation_message(key, correction)
    assert expanded and rule in expanded[:300] and correction not in expanded[:300]
    tail = _msg("assistant", "Got it.")
    history = [_msg("user", expanded), tail]
    digest, kept = br._digest_history(history, tail=1, for_review=True)
    assert f"USER: /preview-report {correction}" in digest["content"]
    assert rule not in digest["content"]
    assert kept == tail and history[0]["content"] == expanded

    replay = _msg("user", f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{expanded}")
    assert br.user_lines([replay]) == f"- {correction}"
    assert br._digest_history([replay, tail], tail=1, for_review=True)[0] == digest

    bare = build_skill_invocation_message(key)
    stacked = build_stacked_skill_invocation_message([key, second], correction)
    assert bare and stacked
    # A channel skill can wrap a command. Persisted rows outlive the gateway's boundary cache.
    monkeypatch.setattr(turns, "_AUTO_LOAD_SCAFFOLDS", OrderedDict())
    for command, expected in [
        (expanded, f"/preview-report {correction}"), (bare, "/preview-report"),
        (stacked[0], f"/preview-report /release-notes {correction}"),
        (build_plan_prompt(correction), f"/plan {correction}"),
    ]:
        event = SimpleNamespace(text=command)
        GatewayTurnPrepareMixin()._hmwa_auto_load_skills(event, "release-notes", "test", "test")
        assert event.text != command and event.text.endswith(command)
        for _ in range(2):
            wrapped = br._digest_history([_msg("user", event.text), tail], tail=1, for_review=True)
            assert wrapped[0]["content"].splitlines()[-1] == f"USER: {expected}"
            turns._AUTO_LOAD_SCAFFOLDS.clear()

    older = [_msg("user", bare), _msg("user", correction), _msg("user", stacked[0])]
    digest = br._digest_history([*older, tail], tail=1, for_review=True)[0]["content"]
    assert [line for line in digest.splitlines() if line.startswith("USER:")] == [
        "USER: /preview-report", f"USER: {correction}", f"USER: /preview-report /release-notes {correction}",
    ]


def test_review_digest_omits_quoted_advice_but_keeps_typed_commands():
    from agent.plan_prompt import build_plan_prompt
    from gateway.inbound_reply_context import reply_pointer
    from session_rules.turns import _SKILL_DIR_NOTE_END

    quote = reply_pointer("I recommend waiting. " * 20, own_message=True)
    auto = ('[IMPORTANT: The "example" skill is auto-loaded. Follow its instructions for this session.]\n'
            f'Body.\n[Skill directory: /skills/example]\nResolve paths, {_SKILL_DIR_NOTE_END}\n\n')
    literal = '[IMPORTANT: The "config" file is broken] please look'
    history = [
        _msg("user", f"{quote}\n\nNo, send the preview."),
        _msg("user", build_plan_prompt("Check the report.")),
        _msg("user", auto),
        _msg("user", auto + "Only the preview."),
        _msg("user", f"{quote}\n\n{auto}Quote first."),
        _msg("user", f"{auto}{quote}\n\nChannel first."),
        _msg("user", literal),
        _msg("assistant", "Noted."),
    ]
    digest = br._digest_history(history, tail=1, for_review=True)[0]["content"]
    assert [line for line in digest.splitlines() if line.startswith("USER:")] == [
        "USER: No, send the preview.", "USER: /plan Check the report.", "USER: Only the preview.",
        "USER: Quote first.", "USER: Channel first.", f"USER: {literal}",
    ]


def test_digest_does_not_turn_a_handoff_or_worker_report_into_a_user_decision():
    from session_rules.turns import SUMMARY_PREFIX, _SUMMARY_END_MARKER

    handoff = f"{SUMMARY_PREFIX}\nEarlier advice.\n\n{_SUMMARY_END_MARKER}\n\nOnly preview the report."
    worker = _msg("user", "[ASYNC DELEGATION RESULT] Wait for approval.")
    notice = {**_msg("user", "Check progress."), "_pre_verify_synthetic": True}
    history = [_msg("user", handoff), worker, notice, _msg("assistant", "Done.")]
    # /btw and plugin forks use the default digest for context, not as learning evidence.
    assert worker["content"] in br._digest_history(history, tail=1)[0]["content"]
    digest = br._digest_history(history, tail=1, for_review=True)[0]["content"]
    assert [line for line in digest.splitlines() if line.startswith("USER:")] == ["USER: Only preview the report."]


def test_digest_does_not_open_tail_on_a_tool_message():
    msgs = []
    for i in range(40):
        msgs.append(_msg("user", "u" + "x" * 50))
        msgs.append(_msg("assistant", "", tool_calls=[
            {"function": {"name": "terminal", "arguments": "{}"}}]))
        msgs.append({"role": "tool", "content": "result " + "w" * 50})
    out = br._digest_history(msgs, tail=2)
    # The verbatim tail (after the digest) must not begin on a bare tool message.
    assert out[1]["role"] != "tool"




# ---------------------------------------------------------------------------
# Cost / configurability controls (issue #87250)
# ---------------------------------------------------------------------------



def test_enabled_false_disables_automatic_review():
    cfg = {"auxiliary": {"background_review": {"enabled": False}}}
    with patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        assert br.load_background_review_settings()[0] is False


def test_unresolvable_review_provider_falls_back_with_visible_warning(caplog):
    """The fork silently ran on the main model with only a debug line (#116055): the fallback must
    name the configured provider and reason at WARNING and reach the agent's user-visible warning rail."""
    import logging

    agent = _FakeAgent()
    emitted = []
    agent._emit_warning = emitted.append
    cfg = {"auxiliary": {"background_review": {"provider": "no-such-provider", "model": "review-model"}}}
    with patch("hermes_cli.config.load_config", return_value=cfg), patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        with caplog.at_level(logging.WARNING, logger="agent.background_review"):
            rt = br._resolve_review_runtime(agent)
            br._resolve_review_runtime(agent)

    assert rt["routed"] is False and rt["model"] == "gpt-5.5"
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings and all("no-such-provider" in w and "review-model" in w for w in warnings)
    assert len(emitted) == 1 and "no-such-provider" in emitted[0]  # once per agent on the user rail


# ---------------------------------------------------------------------------
# The slot's own api_mode beats the gateway's resolved mode (#180500 follow-up)
# ---------------------------------------------------------------------------

_REVIEW_GATEWAY_MODEL = {"provider": "custom", "default": "claude-sonnet-4",
                         "base_url": "http://127.0.0.1:8080", "api_mode": "anthropic_messages"}


class _GatewayParent:
    """A parent on another provider, so the slot's custom review model is a routed route."""

    provider = "openrouter"
    model = "gpt-5.5"
    _credential_pool: Any = None
    request_overrides: dict[str, Any] = {}
    max_tokens = None

    def _current_main_runtime(self):
        return {"api_key": "parent-key", "base_url": "https://openrouter.ai/api/v1",
                "api_mode": "chat_completions"}


def _resolve_review_slot(monkeypatch, slot: dict[str, Any]) -> dict[str, Any]:
    cfg = {"model": dict(_REVIEW_GATEWAY_MODEL), "auxiliary": {"background_review": slot}}
    monkeypatch.setattr("hermes_cli.runtime_provider._get_model_config", lambda: dict(_REVIEW_GATEWAY_MODEL))
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", lambda *a, **k: cfg)
    with patch("hermes_cli.config.load_config", return_value=cfg), \
         patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        return br._resolve_review_runtime(_GatewayParent())


def test_review_slot_api_mode_overrides_the_gateways_messages_mode(monkeypatch):
    """A different review model pointed at the same Anthropic-Messages gateway."""
    rt = _resolve_review_slot(monkeypatch, {"provider": "custom", "model": "review-fast",
                                            "api_mode": "chat_completions"})

    assert rt["routed"] is True
    assert rt["api_mode"] == "chat_completions"


def test_review_slot_api_mode_overrides_the_configured_default_model(monkeypatch):
    """The gateway's own configured model, still with the slot's explicit wire."""
    rt = _resolve_review_slot(monkeypatch, {"provider": "custom", "model": "claude-sonnet-4",
                                            "api_mode": "chat_completions"})

    assert rt["routed"] is True
    assert rt["api_mode"] == "chat_completions"


def test_review_slot_without_api_mode_keeps_the_resolved_mode(monkeypatch):
    rt = _resolve_review_slot(monkeypatch, {"provider": "custom", "model": "claude-sonnet-4"})

    assert rt["routed"] is True
    assert rt["api_mode"] == "anthropic_messages"
