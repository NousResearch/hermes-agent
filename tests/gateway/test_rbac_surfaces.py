"""RBAC surface wiring (stage 1): messaging build, shared group sessions, TUI and ACP.

Covers the P1 seams wired in step B: the TUI agent factory (dashboard-login
subject ``subjects.tui``), the local session policy (ACP ``SessionActor.subject``,
local ``subjects.local``) and messaging builds including the shared-group rule
(only ``default_role``, no per-speaker lookup, Req 24).
"""

import getpass  # noqa: F401  (kept from the earlier local-subject fixture)

from gateway.config import Platform
from gateway.session import SessionSource
from gateway.session_contract import SessionActor
from gateway.session_policy import _resolve_toolsets
from gateway.toolset_access import current_os_subject_id
from gateway.run_turn import GatewayTurnMixin

ACP_SUBJECT = "local:acp-editor"


def _session_actor(subject=ACP_SUBJECT):
    return SessionActor(subject, "profile", frozenset({"session:create", "session:submit"}), "acp-transport")


def _config():
    return {
        "toolset_rbac": {
            "toolset_roles": {
                "owner": ["*"],
                "member": ["web", "todo"],
                "guest": ["todo"],
            },
            "subjects": {
                "telegram": {"123": "member"},
                "tui": {'auth:v1:["basic","hermes","frank"]': "member"},
                "acp": {ACP_SUBJECT: "member"},
                "local": {current_os_subject_id(): "member"},
            },
            "default_role": "guest",
        },
        "platform_toolsets": {"cli": ["web", "terminal", "todo"], "telegram": ["web", "terminal", "todo"]},
        "agent": {},
    }


LOGIN = 'auth:v1:["basic","hermes","frank"]'


class _BuildRunner(GatewayTurnMixin):
    def _delivery_adapter_for(self, source):
        return None


def test_messaging_member_role_filtered():
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="123")
    assert _BuildRunner()._resolve_enabled_toolsets_for_source(_config(), source, "telegram") == ["todo", "web"]


def test_shared_group_session_uses_default_role_only():
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="group-1", user_id="123",
                           chat_type="group", shared_session=True)
    # Explicit member entry exists for 123, but a shared group session must not use it.
    assert _BuildRunner()._resolve_enabled_toolsets_for_source(_config(), source, "telegram") == ["todo"]


def test_tui_factory_filters_by_login_subject(monkeypatch):
    from hermes_cli import config as hermes_config
    from tui_gateway import agent_factory

    monkeypatch.setattr(hermes_config, "load_config", lambda: _config())
    monkeypatch.setattr(agent_factory, "_load_enabled_toolsets_base",
                        lambda platform=None: ["terminal", "todo", "web"])
    assert agent_factory._load_enabled_toolsets("tui", auth_user_id=LOGIN) == ["todo", "web"]
    assert agent_factory._load_enabled_toolsets("tui", auth_user_id=None) == []


def test_tui_factory_without_policy_returns_base(monkeypatch):
    from hermes_cli import config as hermes_config
    from tui_gateway import agent_factory

    monkeypatch.setattr(hermes_config, "load_config", lambda: {"agent": {}})
    monkeypatch.setattr(agent_factory, "_load_enabled_toolsets_base",
                        lambda platform=None: ["terminal", "todo", "web"])
    assert agent_factory._load_enabled_toolsets("tui", auth_user_id=None) == ["terminal", "todo", "web"]


def test_acp_session_filters_by_session_actor_subject():
    actor = _session_actor()
    assert _resolve_toolsets({}, _config(), "acp", False, principal_subject=actor.subject) == {"todo", "web"}
    # A different SessionActor.subject has no explicit entry -> default_role (guest).
    assert _resolve_toolsets({}, _config(), "acp", False,
                             principal_subject=_session_actor("local:other").subject) == {"todo"}
    # Without a SessionActor.subject the seam cannot verify anyone -> fail closed.
    assert _resolve_toolsets({}, _config(), "acp", False) == set()
    # CLI-shaped local sessions keep the OS process subject.
    assert _resolve_toolsets({}, _config(), "cli", False) == {"todo", "web"}


def test_acp_surface_without_subjects_entry_falls_back_to_default_role():
    cfg = _config()
    cfg["toolset_rbac"]["subjects"].pop("acp")
    # acp has default_role (only ``local`` is explicit-entry-only, design §1).
    assert _resolve_toolsets({}, cfg, "acp", False, principal_subject=ACP_SUBJECT) == {"todo"}


def test_tui_local_session_without_transport_login_is_empty():
    # The local session policy seam cannot prove the dashboard login -> fail closed.
    assert _resolve_toolsets({}, _config(), "tui", False) == set()
    assert _resolve_toolsets({}, _config(), "gui", False) == set()
