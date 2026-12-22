"""Gateway footer call-site wiring: the turn's resolved reasoning effort reaches the footer."""

from __future__ import annotations

from gateway.run_turn import GatewayTurnMixin
from gateway.session import Platform, SessionSource


class _Runner(GatewayTurnMixin):
    pass


def _source():
    return SessionSource(platform=Platform.MATTERMOST, chat_id="c", chat_type="dm", user_id="u", is_bot=False)


def _patch_footer_env(monkeypatch, fields):
    import gateway.run as gw_run

    monkeypatch.setattr(
        gw_run, "_load_gateway_config",
        lambda *a, **k: {"display": {"runtime_footer": {"enabled": True, "fields": fields}}},
    )
    monkeypatch.setattr(gw_run, "_platform_config_key", lambda platform: "mattermost")
    monkeypatch.setattr(gw_run, "_terminal_scope_cwd", lambda default="": "")


def test_footer_line_forwards_resolved_effort(monkeypatch):
    _patch_footer_env(monkeypatch, ["model", "effort"])
    result = {"model": "z-ai/glm-5.3-flash", "reasoning_effort": "max", "last_prompt_tokens": 0}
    assert _Runner()._hmwa_runtime_footer_line(result, _source(), 1.0) == "glm-5.3-flash · max"


def test_footer_line_skips_effort_when_result_has_none(monkeypatch):
    _patch_footer_env(monkeypatch, ["model", "effort"])
    result = {"model": "z-ai/glm-5.3-flash", "reasoning_effort": None, "last_prompt_tokens": 0}
    assert _Runner()._hmwa_runtime_footer_line(result, _source(), 1.0) == "glm-5.3-flash"


def test_footer_line_without_effort_field_omits_it(monkeypatch):
    _patch_footer_env(monkeypatch, ["model"])
    result = {"model": "z-ai/glm-5.3-flash", "reasoning_effort": "max", "last_prompt_tokens": 0}
    assert _Runner()._hmwa_runtime_footer_line(result, _source(), 1.0) == "glm-5.3-flash"
