"""Reasoning-effort session scoping in the TUI gateway (desktop backend).

Covers the "desktop reverts thinking to medium after one turn" report:

1. ``_session_info`` must report ``reasoning_effort: "none"`` when reasoning
   is disabled — reporting ``""`` (indistinguishable from "unset") made the
   desktop adopt the empty value after the first turn, wiping its sticky
   "thinking off" pick so every later chat reverted to the default effort.

2. ``config.set key=reasoning`` with a live session must be session-scoped:
   it must NOT rewrite the global ``agent.reasoning_effort`` in config.yaml
   (the desktop model menu applies a per-model preset on every selection,
   which was silently clobbering the user's configured value), and it must
   land on ``create_reasoning_override`` so lazily-built sessions (agent not
   constructed until the first prompt) don't drop the change.

3. ``_load_reasoning_config`` must honor a YAML boolean False
   (``reasoning_effort: false`` / ``off`` / ``no``) as thinking-disabled.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from tui_gateway import server
from tui_gateway.server import _session_info


def _agent(reasoning_config, **overrides):
    return SimpleNamespace(**{
        "reasoning_config": reasoning_config,
        "service_tier": None,
        "model": "glm-5",
        "provider": "zai",
        "session_id": "sess-key",
        **overrides,
    })


class TestSessionInfoReasoningEffort:
    """Disabled reasoning must be reported as 'none', never ''."""

    def test_disabled_reports_none(self) -> None:
        info = _session_info(_agent({"enabled": False}))
        assert info["reasoning_effort"] == "none"

    def test_enabled_reports_effort(self) -> None:
        info = _session_info(_agent({"enabled": True, "effort": "high"}))
        assert info["reasoning_effort"] == "high"

    def test_unset_reports_empty(self) -> None:
        info = _session_info(_agent(None))
        assert info["reasoning_effort"] == ""
        assert info["reasoning_effort_wire"] == ""

    def test_wire_level_is_what_the_route_actually_sends(self) -> None:
        """`ultra` is a Hermes-internal step (#61634): the route clamps it, and the Desktop must be able to
        say so ("ultra sends max on this route") instead of presenting Ultra as a distinct wire level."""
        info = _session_info(_agent({"enabled": True, "effort": "ultra"}))
        assert info["reasoning_effort"] == "ultra"
        assert info["reasoning_effort_wire"] == "max"
        # Verbatim levels report themselves, so clients only annotate a real clamp.
        assert _session_info(_agent({"enabled": True, "effort": "high"}))["reasoning_effort_wire"] == "high"
        assert _session_info(_agent({"enabled": False}))["reasoning_effort_wire"] == ""
        # On the Codex app-server ``ultra`` is codex's own harness mode, sent verbatim.
        app_server = _agent({"enabled": True, "effort": "ultra"}, provider="openai-codex",
                            model="gpt-5.6-sol", api_mode="codex_app_server")
        assert _session_info(app_server)["reasoning_effort_wire"] == "ultra"


class TestConfigSetReasoningSessionScope:
    """Session-targeted reasoning changes must not touch global config."""

    def _dispatch(self, params: dict) -> dict:
        handler = server._methods["config.set"]
        return handler("rid-1", params)

    def test_session_scoped_set_skips_global_write(self) -> None:
        agent = _agent(None)
        session = {"session_key": "k1", "agent": agent}
        with patch.dict(server._sessions, {"s1": session}, clear=False), \
                patch.object(server, "_write_config_key") as write_key, \
                patch.object(server, "_persist_live_session_runtime"), \
                patch.object(server, "_emit"):
            resp = self._dispatch(
                {"key": "reasoning", "session_id": "s1", "value": "none"}
            )
        assert resp["result"]["value"] == "none"
        assert agent.reasoning_config == {"enabled": False}
        write_key.assert_not_called()


    def test_auto_releases_session_pin_and_restores_model_default(self) -> None:
        agent = _agent({"enabled": False})
        session = {"session_key": "k1", "agent": agent,
                   "create_reasoning_override": {"enabled": False}}
        cfg = {"agent": {"reasoning_effort": "high",
                         "reasoning_overrides": {"glm-5": "low"}}}
        with patch.dict(server._sessions, {"s1": session}, clear=False), \
                patch.object(server, "_load_cfg", return_value=cfg), \
                patch.object(server, "_write_config_key") as write_key, \
                patch.object(server, "_persist_live_session_runtime"), \
                patch.object(server, "_emit"):
            resp = self._dispatch(
                {"key": "reasoning", "session_id": "s1", "value": "auto", "scope": "session"}
            )
        assert resp["result"]["value"] == "auto"
        assert "create_reasoning_override" not in session
        assert agent.reasoning_config == {"enabled": True, "effort": "low"}
        write_key.assert_not_called()

    def test_auto_on_lazy_session_removes_deferred_override(self) -> None:
        session = {"session_key": "k-lazy", "agent": None,
                   "create_reasoning_override": {"enabled": False}}
        with patch.dict(server._sessions, {"s1": session}, clear=False), \
                patch.object(server, "_write_config_key") as write_key:
            resp = self._dispatch(
                {"key": "reasoning", "session_id": "s1", "value": "auto", "scope": "session"}
            )
        assert resp["result"]["value"] == "auto"
        assert "create_reasoning_override" not in session
        assert "reasoning_config_override" not in server._deferred_build_agent_kwargs(session, session_db=None)
        write_key.assert_not_called()

    def test_auto_on_lazy_resume_releases_stored_reasoning(self) -> None:
        session = {"session_key": "k-resume", "agent": None,
                   "resume_runtime_overrides": {
                       "model_override": {"model": "glm-5", "provider": "openrouter"},
                       "provider_override": "openrouter",
                       "reasoning_config_override": {"enabled": False}}}
        with patch.dict(server._sessions, {"s1": session}, clear=False), \
                patch.object(server, "_write_config_key") as write_key:
            resp = self._dispatch(
                {"key": "reasoning", "session_id": "s1", "value": "auto", "scope": "session"}
            )
        assert resp["result"]["value"] == "auto"
        kwargs = server._deferred_build_agent_kwargs(session, session_db=None)
        assert "reasoning_config_override" not in kwargs
        assert kwargs["model_override"]["model"] == "glm-5"
        write_key.assert_not_called()

    def test_auto_persists_inheritance_instead_of_a_frozen_effort(self):
        import contextlib

        stored = {"reasoning_config": {"enabled": False}}

        class FakeSessions:
            def get(self, session_id):
                return SimpleNamespace(model_config=dict(stored))

            def replace_session_config(self, session_id, command):
                stored.clear()
                stored.update(command.model_config)

        persistence = SimpleNamespace(sessions=FakeSessions())
        agent = _agent(
            {"enabled": False},
            _session_db=object(),
            base_url="",
            api_mode="",
        )
        session = {
            "session_key": "k1",
            "agent": agent,
            "create_reasoning_override": {"enabled": False},
        }
        cfg = {"agent": {"reasoning_effort": "high",
                         "reasoning_overrides": {"glm-5": "low"}}}

        with patch.dict(server._sessions, {"s1": session}, clear=False), \
                patch.object(server, "_load_cfg", return_value=cfg), \
                patch.object(server, "_persistence_for",
                             return_value=contextlib.nullcontext(persistence)), \
                patch.object(server, "_write_config_key") as write_key, \
                patch.object(server, "_emit"):
            resp = self._dispatch({
                "key": "reasoning", "session_id": "s1",
                "value": "auto", "scope": "session",
            })

        assert resp["result"]["value"] == "auto"
        assert agent.reasoning_config == {"enabled": True, "effort": "low"}
        restored = server._stored_session_runtime_overrides({
            "model": "glm-5",
            "model_config": stored,
        })
        assert "reasoning_config_override" not in restored
        assert restored["model_override"]["model"] == "glm-5"
        write_key.assert_not_called()

    def test_lazy_resume_prefers_new_explicit_reasoning(self):
        session = {
            "session_key": "k-resume",
            "agent": None,
            "resume_runtime_overrides": {
                "model_override": {"model": "glm-5", "provider": "openrouter"},
                "provider_override": "openrouter",
                "reasoning_config_override": {"enabled": True, "effort": "high"},
            },
        }

        with patch.dict(server._sessions, {"s1": session}, clear=False), \
                patch.object(server, "_write_config_key") as write_key:
            resp = self._dispatch({
                "key": "reasoning", "session_id": "s1",
                "value": "none", "scope": "session",
            })

        assert resp["result"]["value"] == "none"
        kwargs = server._deferred_build_agent_kwargs(session, session_db=None)
        assert kwargs["reasoning_config_override"] == {"enabled": False}
        assert kwargs["model_override"]["model"] == "glm-5"
        write_key.assert_not_called()

    def test_explicit_model_switch_reasoning_releases_inheritance(self):
        agent = _agent({"enabled": True, "effort": "low"})
        session = {"agent": agent, "reasoning_inherit": True}

        with patch.object(server, "_persist_live_session_runtime"), \
                patch.object(server, "_emit_session_info"):
            server._apply_switch_reasoning(
                "s1", session, agent, "high",
                persist_global=False, one_turn=False,
            )

        assert agent.reasoning_config == {"enabled": True, "effort": "high"}
        assert session.get("reasoning_inherit") is not True

    def test_auto_without_session_does_not_write_global_config(self) -> None:
        with patch.object(server, "_write_config_key") as write_key:
            resp = self._dispatch({"key": "reasoning", "value": "auto"})
        assert "error" in resp
        write_key.assert_not_called()

    def test_no_session_persists_globally(self) -> None:
        with patch.object(server, "_write_config_key") as write_key:
            resp = self._dispatch({"key": "reasoning", "value": "low"})
        assert resp["result"]["value"] == "low"
        write_key.assert_called_once_with("agent.reasoning_effort", "low")

    def test_unknown_value_rejected(self) -> None:
        resp = self._dispatch({"key": "reasoning", "value": "bogus"})
        assert "error" in resp


class TestLoadReasoningConfigYamlBoolean:
    """YAML `reasoning_effort: false` means disabled, not default."""

    def test_boolean_false_disables(self) -> None:
        with patch.object(
            server, "_load_cfg", return_value={"agent": {"reasoning_effort": False}}
        ):
            assert server._load_reasoning_config() == {"enabled": False}

    def test_string_false_disables(self) -> None:
        with patch.object(
            server, "_load_cfg", return_value={"agent": {"reasoning_effort": "false"}}
        ):
            assert server._load_reasoning_config() == {"enabled": False}


class TestSessionNoneReachesDeepSeekWire:
    """Desktop ``config.set value=none`` must disable DeepSeek V4 thinking.

    ``{effort: "none"}`` without ``enabled: False`` is what ``_session_info``
    already reports as Off; the profile used to ignore it and send enabled.
    """

    def test_session_info_effort_none_without_enabled_reports_none(self) -> None:
        info = _session_info(_agent({"effort": "none"}))
        assert info["reasoning_effort"] == "none"

    def test_config_set_none_on_lazy_session_pins_disabled_override(self) -> None:
        session = {"session_key": "k-lazy", "agent": None}
        with patch.dict(server._sessions, {"s-lazy": session}, clear=False), \
                patch.object(server, "_write_config_key") as write_key:
            resp = server._methods["config.set"](
                "rid-1", {"key": "reasoning", "session_id": "s-lazy", "value": "none"}
            )
        assert resp["result"]["value"] == "none"
        assert session["create_reasoning_override"] == {"enabled": False}
        write_key.assert_not_called()
        kw = server._deferred_build_agent_kwargs(session, session_db=None)
        assert kw["reasoning_config_override"] == {"enabled": False}

    def test_effort_none_override_emits_thinking_disabled(self) -> None:
        import model_tools
        import providers
        from agent.transports.chat_completions import ChatCompletionsTransport

        profile = providers.get_provider_profile("deepseek")
        kwargs = ChatCompletionsTransport().build_kwargs(
            model="deepseek-v4.1-flash-expires-on-0910",
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=profile,
            reasoning_config={"effort": "none"},
            base_url="https://api.deepseek.com/v1",
            provider_name="deepseek",
        )
        assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
        assert "reasoning_effort" not in kwargs

