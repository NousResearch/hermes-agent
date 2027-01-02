"""#124211: a Bot Chat capability refresh must rebuild tools[] through the surface's own
builder (what a fresh desktop/TUI session gets), not just the system prompt."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agent.conversation_loop import _restore_or_build_system_prompt

STORED_PROMPT = (
    "SYSTEM PROMPT BODY\n\nConversation started: Monday, January 05, 2026\n"
    "Model: test-model\nProvider: openrouter\nPlatform: desktop"
)


def _stale_bot_chat_agent(platform: str):
    db = MagicMock()
    db.get_session.return_value = {"system_prompt": STORED_PROMPT, "tool_names": None}
    agent = MagicMock()
    agent._cached_system_prompt = None
    agent.session_id = "test-session-id"
    agent.model = "test-model"
    agent.provider = "openrouter"
    agent.platform = platform
    agent._session_db = db
    agent._use_prompt_caching = False
    agent._build_system_prompt = MagicMock(return_value="NEW_PROMPT")
    agent.enabled_toolsets = ["web"]
    agent.disabled_toolsets = None
    agent.tools = [{"type": "function", "function": {"name": "web_search", "parameters": {}}}]
    agent.valid_tool_names = {"web_search"}
    agent._bot_mode_protocol = True
    agent._session_title_hint = "Bot Chat"
    agent._surface_switch_note = ""
    agent._gateway_turn_context_notes = ""
    return agent, db


def _run_stale_refresh(agent):
    builder = MagicMock(return_value=["terminal", "file", "desktop_ui"])
    with (
        patch("bots.roster_probe.stored_prompt_capability_stale", return_value=True),
        patch("tui_gateway.server._load_enabled_toolsets", builder),
        patch("tui_gateway.server._load_disabled_toolsets", return_value=["computer_use"]),
        patch("agent.tool_snapshot.refresh_agent_mcp_tools", return_value=set()) as refresh,
    ):
        _restore_or_build_system_prompt(agent, None, [{"role": "user", "content": "hi"}])
    assert agent._cached_system_prompt == "NEW_PROMPT"
    return builder, refresh


def test_first_submit_claims_bot_chat_before_prompt_and_tool_selection(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agent.system_prompt import _bot_mode_parts
    from persistence_assembly import open_persistence, profile_scope
    from tools.message_agent_tool import message_agent_authorized
    from tui_gateway import server

    home = tmp_path / "profile"
    peer = home / "profiles" / "peer"
    peer.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "profile.yaml").write_text("display_name: Kevin\n", encoding="utf-8")
    (peer / "profile.yaml").write_text("ui_meta: {hermes-bots: {}}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as db:
        for sid in ("first", "duplicate"):
            session = {"session_key": sid, "profile_home": str(home), "source": "gui", "pending_hidden": True,
                       "model_override": {"model": "test-model"}, "pending_title": "Bot Chat"}
            assert server._ensure_session_db_row(session)
            agent = SimpleNamespace(session_id=sid, persistence=db, _session_db=db, _session_title_hint="Bot Chat")
            owns_chat = sid == "first"
            assert (db.sessions.get_title(sid) == "Bot Chat") is owns_chat
            assert ('"Kevin"' in "\n".join(_bot_mode_parts(agent))) is owns_chat
            assert message_agent_authorized(agent) is owns_chat


def test_branch_does_not_inherit_bot_chat_identity(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_seed import seed_session
    from tools.message_agent_tool import ensure_message_agent_tool, message_agent_authorized
    from tui_gateway import server

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "profile.yaml").write_text("display_name: FirstBot\n", encoding="utf-8")
    history = [{"role": "user", "content": "hello"}]
    with open_persistence(profile_scope(home=home)) as db:
        def agent_for(sid):
            return AIAgent(session_db=db, persistence=db, session_id=sid, model="test-model", platform="cli",
                           provider="custom", base_url="http://localhost:1/v1", api_key="unused", quiet_mode=True,
                           enabled_toolsets=[], skip_memory=True)

        seed_session(db, "parent", "cli", model="test-model")
        db.sessions.set_title("parent", "Bot Chat")
        parent = agent_for("parent")
        try:
            _restore_or_build_system_prompt(parent, None, [])
            assert '"FirstBot"' in parent._cached_system_prompt
            server._persist_branch(db, "child", "parent", "Branch", history, source="cli", cwd=str(tmp_path),
                                   profile_name="default", model="test-model")
            sibling = home / "profiles" / "peer"
            sibling.mkdir(parents=True)
            (sibling / "profile.yaml").write_text("ui_meta: {hermes-bots: {}}\n", encoding="utf-8")
            child = agent_for("child")
            try:
                _restore_or_build_system_prompt(child, None, history)
                assert message_agent_authorized(child)  # an owner CLI session
                assert "Capability epoch:" not in child._cached_system_prompt
            finally:
                child.close()
            from agent.prompt_refresh import refresh_warm_prompt

            (home / "profile.yaml").write_text("display_name: NextBot\n", encoding="utf-8")
            refresh_warm_prompt(parent, None, history)
            if parent._cached_system_prompt is None:
                _restore_or_build_system_prompt(parent, None, history)
            assert '"NextBot"' in parent._cached_system_prompt
            assert message_agent_authorized(parent) and ensure_message_agent_tool(parent)
            db.sessions.set_title("parent", "Former Bot Chat")
            refresh_warm_prompt(parent, None, history)
            if parent._cached_system_prompt is None:
                _restore_or_build_system_prompt(parent, None, history)
            assert message_agent_authorized(parent)  # still the owner's CLI session
            parent.platform = "telegram"
            assert not message_agent_authorized(parent) and not ensure_message_agent_tool(parent)
            assert "message_agent" not in parent.valid_tool_names
            assert "Capability epoch:" not in parent._cached_system_prompt
        finally:
            parent.close()


def test_stale_epoch_rebuilds_tools_through_the_surface_builder():
    """The selection handed to the rebuild is the desktop builder's answer for THIS surface
    (never a `platform_toolsets.<surface>` lookup, which resolves to no tools), a disabled
    toolset is not carried forward, and the result is re-pinned for the next turn."""
    agent, db = _stale_bot_chat_agent("desktop")

    builder, refresh = _run_stale_refresh(agent)

    builder.assert_called_once_with("desktop")
    kwargs = refresh.call_args.kwargs
    assert kwargs["enabled_override"] == ["terminal", "file", "desktop_ui"]
    assert kwargs["disabled_override"] == ["computer_use"]
    assert not kwargs.get("preserve_prefix")
    assert db.update_session_tool_names.called


def test_stale_epoch_leaves_a_per_process_surface_alone():
    """A CLI resume builds a fresh agent from config every process; the desktop builder's
    fold-in (client-surface toolsets) must not be applied to it."""
    agent, _db = _stale_bot_chat_agent("cli")

    builder, refresh = _run_stale_refresh(agent)

    builder.assert_not_called()
    refresh.assert_not_called()


def test_frozen_session_policy_wins_over_live_surface_config():
    """A gateway-owned session runs under its frozen launch policy: the refresh re-pins the
    policy's toolsets and never consults the live-config surface builder."""
    from gateway.session_policy import _ACTIVE_POLICY
    agent, _db = _stale_bot_chat_agent("desktop")
    token = _ACTIVE_POLICY.set(MagicMock(toolsets=("file", "web")))
    try:
        builder, refresh = _run_stale_refresh(agent)
    finally:
        _ACTIVE_POLICY.reset(token)

    builder.assert_not_called()
    assert refresh.call_args.kwargs["enabled_override"] == ["file", "web"]
    assert refresh.call_args.kwargs.get("disabled_override") is None
