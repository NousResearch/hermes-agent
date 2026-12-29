"""``hermes config set`` hands the Desktop agent the line that draws the setting's switch in its reply."""

import re
from pathlib import Path

from agent.delegation_context import delegated_child_context
from gateway.session_surface import surface_turn_scope
from hermes_cli.config_key_notices import CHAT_CONTROL_KEYS, chat_setting_notice
from terminal_backends.local import _inject_session_context_env

ROOT = Path(__file__).resolve().parents[2]


def test_the_switch_is_offered_only_where_the_app_draws_it_and_for_the_chats_own_agent(monkeypatch):
    policy = (ROOT / "apps/desktop/src/app/settings/chat-setting-policy.ts").read_text(encoding="utf-8")
    drawn = policy.split("CONTROL_KEYS", 1)[1].split("])", 1)[0]
    assert CHAT_CONTROL_KEYS == set(re.findall(r"^  '([\w.]+)'", drawn, re.MULTILINE))

    def notice(surface, key="timezone", agent="default"):
        env = {"HERMES_SESSION_REPLY_SURFACE": "desktop"}  # a nested Hermes inherits its launcher's answer
        with surface_turn_scope({"surface": surface}):
            _inject_session_context_env(env)
        monkeypatch.setenv("HERMES_SESSION_REPLY_SURFACE", env.get("HERMES_SESSION_REPLY_SURFACE", ""))
        monkeypatch.setenv("HERMES_SESSION_PROFILE", agent)
        return chat_setting_notice(key)

    monkeypatch.setattr("hermes_cli.profiles.get_active_profile_name", lambda: "default")
    assert '::setting{key="timezone"}' in notice("desktop")
    assert '::setting{key="terminal.timeout"}' in notice("desktop", "terminal")
    assert [notice("cli"), notice("tui"), notice(None)] == ["", "", ""]
    with delegated_child_context():
        assert notice("desktop") == ""  # a subagent answers its parent, not the app
    assert notice("desktop", agent="writer") == ""  # ``hermes -p other config set``: another agent's value
    assert [notice("desktop", key) for key in ("approvals.mode", "approvals", "tts.provider")] == ["", "", ""]
