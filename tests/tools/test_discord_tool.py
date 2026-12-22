"""Tests for the Discord server introspection and management tool."""

import json
from unittest.mock import MagicMock, patch

import pytest

from tools.discord_tool import (
    DiscordAPIError,
    _ACTIONS,
    _ADMIN_ACTIONS,
    _CORE_ACTIONS,
    _available_actions,
    _fetch_capabilities,
    _discord_request,
    _get_bot_token,
    _load_allowed_actions_config,
    _reset_capability_cache,
    check_discord_tool_requirements,
    discord_admin_handler,
    discord_core,
    get_dynamic_schema_admin,
    get_dynamic_schema_core,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_urlopen(response_data, status=200):
    """Create a mock for urllib.request.urlopen."""
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.read.return_value = json.dumps(response_data).encode("utf-8")
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


# ---------------------------------------------------------------------------
# Token / check_fn
# ---------------------------------------------------------------------------

class TestCheckRequirements:
    @pytest.mark.parametrize("token, expected", [(None, False), ("test-token-123", True)])
    def test_requirements_follow_token(self, monkeypatch, token, expected):
        if token is None:
            monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        else:
            monkeypatch.setenv("DISCORD_BOT_TOKEN", token)
        assert check_discord_tool_requirements() is expected

    def test_get_bot_token(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "  my-token  ")
        assert _get_bot_token() == "my-token"

    def test_multiplex_scope_token_wins_over_process_environment(self, monkeypatch):
        from agent import secret_scope

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope(
            {"DISCORD_BOT_TOKEN": "  active-profile-token  "}
        )
        try:
            assert _get_bot_token() == "active-profile-token"
            assert check_discord_tool_requirements() is True
        finally:
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

    def test_multiplex_scope_missing_token_fails_closed(self, monkeypatch):
        from agent import secret_scope
        from tools.registry import invalidate_check_fn_cache, registry

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        invalidate_check_fn_cache()
        try:
            assert _get_bot_token() is None
            assert check_discord_tool_requirements() is False
            assert registry.get_definitions({"discord", "discord_admin"}) == []
        finally:
            invalidate_check_fn_cache()
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

    def test_non_multiplex_scope_miss_keeps_environment_compatibility(self, monkeypatch):
        from agent import secret_scope

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "process-token")
        secret_scope.set_multiplex_active(False)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        try:
            assert _get_bot_token() == "process-token"
            assert check_discord_tool_requirements() is True
        finally:
            secret_scope.reset_secret_scope(scope_token)

    def test_gateway_tool_prompt_gate_uses_active_profile_token(self, monkeypatch):
        from agent import secret_scope
        from gateway.session import _discord_tools_loaded

        monkeypatch.setenv("DISCORD_BOT_TOKEN", "another-profile-token")
        secret_scope.set_multiplex_active(True)
        scope_token = secret_scope.set_secret_scope({"UNRELATED_SECRET": "value"})
        try:
            with patch("hermes_cli.config.load_config") as load_config:
                assert _discord_tools_loaded() is False
                load_config.assert_not_called()
        finally:
            secret_scope.reset_secret_scope(scope_token)
            secret_scope.set_multiplex_active(False)

# ---------------------------------------------------------------------------
# Channel type names
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Discord API request helper
# ---------------------------------------------------------------------------

class TestDiscordRequest:
    @patch("tools.discord_tool.urllib.request.urlopen")
    def test_get_request(self, mock_urlopen_fn):
        mock_urlopen_fn.return_value = _mock_urlopen({"ok": True})
        result = _discord_request("GET", "/test", "token123")
        assert result == {"ok": True}

        # Verify the request was constructed correctly
        call_args = mock_urlopen_fn.call_args
        req = call_args[0][0]
        assert "https://discord.com/api/v10/test" in req.full_url
        assert req.get_header("Authorization") == "Bot token123"
        assert req.get_method() == "GET"


    @patch("tools.discord_tool.urllib.request.urlopen")
    def test_response_body_size_limit(self, mock_urlopen_fn, monkeypatch):
        monkeypatch.setattr("tools.discord_tool._DISCORD_RESPONSE_BODY_MAX_BYTES", 8)
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b"x" * 9
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen_fn.return_value = mock_resp

        with pytest.raises(DiscordAPIError) as exc_info:
            _discord_request("GET", "/test", "tok")

        assert exc_info.value.status == 502
        assert "response body exceeded 8 bytes" in exc_info.value.body
        mock_resp.read.assert_called_once_with(9)


# ---------------------------------------------------------------------------
# Main handler: validation
# ---------------------------------------------------------------------------

class TestDiscordServerValidation:
    def test_no_token(self, monkeypatch):
        monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "error" in result
        assert "DISCORD_BOT_TOKEN" in result["error"]


    def test_missing_multiple_params(self, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        result = json.loads(discord_admin_handler(action="add_role"))
        assert "error" in result
        assert "guild_id" in result["error"]
        assert "user_id" in result["error"]
        assert "role_id" in result["error"]


# ---------------------------------------------------------------------------
# Action: list_channels
# ---------------------------------------------------------------------------

class TestListChannels:
    @patch("tools.discord_tool._discord_request")
    def test_list_channels_organized(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {"id": "10", "name": "General", "type": 4, "position": 0, "parent_id": None},
            {"id": "11", "name": "chat", "type": 0, "position": 0, "parent_id": "10", "topic": "Main chat", "nsfw": False},
            {"id": "12", "name": "voice", "type": 2, "position": 1, "parent_id": "10", "topic": None, "nsfw": False},
            {"id": "13", "name": "no-category", "type": 0, "position": 0, "parent_id": None, "topic": None, "nsfw": False},
        ]
        result = json.loads(discord_admin_handler(action="list_channels", guild_id="111"))
        assert result["total_channels"] == 3  # excludes the category itself
        groups = result["channel_groups"]
        # Uncategorized first
        assert groups[0]["category"] is None
        assert len(groups[0]["channels"]) == 1
        assert groups[0]["channels"][0]["name"] == "no-category"
        # Then the category
        assert groups[1]["category"]["name"] == "General"
        assert len(groups[1]["channels"]) == 2


# ---------------------------------------------------------------------------
# Action: list_roles
# ---------------------------------------------------------------------------

class TestListRoles:
    @patch("tools.discord_tool._discord_request")
    def test_list_roles_sorted(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {"id": "1", "name": "@everyone", "position": 0, "color": 0, "mentionable": False, "managed": False, "hoist": False},
            {"id": "2", "name": "Admin", "position": 2, "color": 16711680, "mentionable": True, "managed": False, "hoist": True},
            {"id": "3", "name": "Mod", "position": 1, "color": 255, "mentionable": True, "managed": False, "hoist": True},
        ]
        result = json.loads(discord_admin_handler(action="list_roles", guild_id="111"))
        assert result["count"] == 3
        # Should be sorted by position descending
        assert result["roles"][0]["name"] == "Admin"
        assert result["roles"][0]["color"] == "#ff0000"
        assert result["roles"][1]["name"] == "Mod"
        assert result["roles"][2]["name"] == "@everyone"


# ---------------------------------------------------------------------------
# Action: search_members
# ---------------------------------------------------------------------------

class TestSearchMembers:
    @patch("tools.discord_tool._discord_request")
    def test_search_members_limit_capped(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = []
        discord_core(action="search_members", guild_id="111", query="x", limit=200)
        call_params = mock_req.call_args[1]["params"]
        assert call_params["limit"] == "100"  # Capped at 100


# ---------------------------------------------------------------------------
# Action: fetch_messages
# ---------------------------------------------------------------------------

class TestFetchMessages:
    @patch("tools.discord_tool._discord_request")
    def test_fetch_messages(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = [
            {
                "id": "1001",
                "content": "Hello world",
                "author": {"id": "42", "username": "user1", "global_name": "User One", "bot": False},
                "timestamp": "2024-01-01T12:00:00Z",
                "edited_timestamp": None,
                "attachments": [],
                "pinned": False,
            },
        ]
        result = json.loads(discord_core(action="fetch_messages", channel_id="11"))
        assert result["count"] == 1
        assert result["messages"][0]["content"] == "Hello world"
        assert result["messages"][0]["author"]["username"] == "user1"


# ---------------------------------------------------------------------------
# Action: create_thread
# ---------------------------------------------------------------------------

class TestCreateThread:
    @patch("tools.discord_tool._discord_request")
    def test_create_standalone_thread(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "800", "name": "New Thread"}
        result = json.loads(discord_core(action="create_thread", channel_id="11", name="New Thread"))
        assert result["success"] is True
        assert result["thread_id"] == "800"
        # Verify the API call
        mock_req.assert_called_once_with(
            "POST", "/channels/11/threads", "test-token",
            body={"name": "New Thread", "auto_archive_duration": 1440, "type": 11},
        )

    @patch("tools.discord_tool._discord_request")
    def test_create_thread_from_message(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.return_value = {"id": "801", "name": "Discussion"}
        result = json.loads(discord_core(
            action="create_thread", channel_id="11", name="Discussion", message_id="1001",
        ))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "POST", "/channels/11/messages/1001/threads", "test-token",
            body={"name": "Discussion", "auto_archive_duration": 1440},
        )


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    @patch("tools.discord_tool._discord_request")
    def test_api_error_handled(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = DiscordAPIError(403, '{"message": "Missing Access"}')
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "error" in result
        assert "403" in result["error"]

    @patch("tools.discord_tool._discord_request")
    def test_unexpected_error_handled_core(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "test-token")
        mock_req.side_effect = RuntimeError("something broke")
        result = json.loads(discord_core(action="fetch_messages", channel_id="11"))
        assert "error" in result
        assert "something broke" in result["error"]


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

class TestRegistration:

    def test_all_actions_covered(self):
        """Core + admin actions should cover all known actions."""
        assert set(_CORE_ACTIONS.keys()) | set(_ADMIN_ACTIONS.keys()) == set(_ACTIONS.keys())
        assert set(_CORE_ACTIONS.keys()) & set(_ADMIN_ACTIONS.keys()) == set()


# ---------------------------------------------------------------------------
# Toolset: discord / discord_admin only in hermes-discord
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Capability detection (privileged intents)
# ---------------------------------------------------------------------------

class TestCapabilityDetection:
    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    @patch("tools.discord_tool._discord_request")
    def test_both_intents_enabled(self, mock_req):
        # flags: GUILD_MEMBERS (1<<14) + MESSAGE_CONTENT (1<<18) = 278528
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        caps = _fetch_capabilities("tok")
        assert caps["has_members_intent"] is True
        assert caps["has_message_content"] is True
        assert caps["detected"] is True


    @patch("tools.discord_tool._discord_request")
    def test_detection_failure_is_permissive(self, mock_req):
        """If detection fails (network/401/revoked token), expose everything
        and let runtime errors surface. Silent failure should never hide
        actions the bot actually has."""
        mock_req.side_effect = DiscordAPIError(401, "unauthorized")
        caps = _fetch_capabilities("tok")
        assert caps["detected"] is False
        assert caps["has_members_intent"] is True
        assert caps["has_message_content"] is True


class TestNonBlockingCapabilityDetection:
    """The schema-build path must never block on a discord.com HTTP call.

    ``_detect_capabilities_nonblocking`` resolves memory cache → disk cache →
    permissive default (+ background detect), keeping the ~2s blocking
    detection off the first-token critical path (TTFT fix, July 2026).
    """

    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    def test_memory_cache_hit_no_network(self):
        from tools.discord_tool import _capability_cache, _detect_capabilities_nonblocking
        caps_in = {"has_members_intent": False, "has_message_content": True, "detected": True}
        _capability_cache["tok"] = caps_in
        with patch("tools.discord_tool._discord_request") as mock_req:
            caps = _detect_capabilities_nonblocking("tok")
        assert caps == caps_in
        mock_req.assert_not_called()


    def test_disk_cache_expires(self, tmp_path, monkeypatch):
        import time as _time

        import tools.discord_tool as dt
        monkeypatch.setattr(
            dt, "_capability_disk_cache_path",
            lambda: tmp_path / "discord_capabilities.json",
        )
        caps_in = {"has_members_intent": True, "has_message_content": True, "detected": True}
        dt._save_caps_to_disk("tok", caps_in)
        # Rewrite timestamp to be stale
        import json as _json
        p = tmp_path / "discord_capabilities.json"
        data = _json.loads(p.read_text())
        for entry in data.values():
            entry["ts"] = _time.time() - dt._CAPABILITY_DISK_TTL_SECONDS - 10
        p.write_text(_json.dumps(data))
        assert dt._load_caps_from_disk("tok") is None

    def test_cache_is_keyed_by_token(self, tmp_path, monkeypatch):
        """Regression: token A's capabilities must not leak to token B.

        A single global cache once served the first token's capabilities to every
        later token, producing wrong schema gating for rotated or multi-token
        deployments. Both the memory cache and the disk cache are per-token.
        """
        import tools.discord_tool as dt
        monkeypatch.setattr(
            dt, "_capability_disk_cache_path",
            lambda: tmp_path / "discord_capabilities.json",
        )
        dt._save_caps_to_disk(
            "tok_a", {"has_members_intent": True, "has_message_content": True, "detected": True})
        dt._save_caps_to_disk(
            "tok_b", {"has_members_intent": False, "has_message_content": False, "detected": True})

        with patch("tools.discord_tool._discord_request") as mock_req, \
             patch("tools.discord_tool.threading.Thread") as mock_thread:
            caps_a = dt._detect_capabilities_nonblocking("tok_a")
            caps_b = dt._detect_capabilities_nonblocking("tok_b")
            assert caps_a["has_members_intent"] is True
            assert caps_a["has_message_content"] is True
            assert caps_b["has_members_intent"] is False
            assert caps_b["has_message_content"] is False

            # Repeat calls are served from each token's own memory entry, not disk.
            monkeypatch.setattr(dt, "_load_caps_from_disk", lambda _token: None)
            assert dt._detect_capabilities_nonblocking("tok_a") == caps_a
            assert dt._detect_capabilities_nonblocking("tok_b") == caps_b
        mock_req.assert_not_called()
        mock_thread.assert_not_called()

    def test_schema_build_uses_nonblocking_path(self, monkeypatch):
        """get_dynamic_schema_core must not call the blocking detection."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        with patch("tools.discord_tool._load_caps_from_disk", return_value=None), \
             patch("tools.discord_tool.threading.Thread") as mock_thread, \
             patch("tools.discord_tool._discord_request") as mock_req:
            schema = get_dynamic_schema_core()
        # No blocking HTTP call happened on the schema-build path
        mock_req.assert_not_called()
        # Background detection was scheduled exactly once
        assert mock_thread.call_count == 1
        assert schema is not None
        actions = set(schema["parameters"]["properties"]["action"]["enum"])
        assert actions == set(_CORE_ACTIONS.keys())  # permissive default


# ---------------------------------------------------------------------------
# Config allowlist
# ---------------------------------------------------------------------------

class TestConfigAllowlist:
    @pytest.fixture(autouse=True)
    def _reset_tools_logger(self):
        """Restore the ``tools`` logger level after cross-test pollution.

        ``AIAgent(quiet_mode=True)`` globally sets ``tools`` and
        ``tools.*`` children to ``ERROR`` (see run_agent.py quiet_mode
        block).  A persistent test process keeps that setting, so a
        streaming test will silence WARNING-level logs from
        ``tools.discord_tool`` for every test that follows.  Reset here so
        ``caplog`` can capture warnings regardless of earlier tests.
        """
        import logging as _logging
        _prev_tools = _logging.getLogger("tools").level
        _prev_dt = _logging.getLogger("tools.discord_tool").level
        _logging.getLogger("tools").setLevel(_logging.NOTSET)
        _logging.getLogger("tools.discord_tool").setLevel(_logging.NOTSET)
        try:
            yield
        finally:
            _logging.getLogger("tools").setLevel(_prev_tools)
            _logging.getLogger("tools.discord_tool").setLevel(_prev_dt)

    def test_empty_string_returns_none(self, monkeypatch):
        """Empty config means no allowlist — all actions visible."""
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        assert _load_allowed_actions_config() is None

    def test_comma_separated_string(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,list_channels,fetch_messages"}},
        )
        result = _load_allowed_actions_config()
        assert result == ["list_guilds", "list_channels", "fetch_messages"]


    def test_config_load_failure_is_permissive(self, monkeypatch):
        """If config can't be loaded at all, fall back to None (all allowed)."""
        def bad_load():
            raise RuntimeError("disk gone")
        monkeypatch.setattr("hermes_cli.config.load_config", bad_load)
        assert _load_allowed_actions_config() is None


# ---------------------------------------------------------------------------
# Action filtering combines intents + allowlist
# ---------------------------------------------------------------------------

class TestAvailableActions:
    def test_all_available_when_unrestricted(self):
        caps = {"detected": True, "has_members_intent": True, "has_message_content": True}
        assert _available_actions(caps, None) == list(_ACTIONS.keys())

    def test_no_members_intent_hides_member_actions(self):
        caps = {"detected": True, "has_members_intent": False, "has_message_content": True}
        actions = _available_actions(caps, None)
        assert "search_members" not in actions
        assert "member_info" not in actions
        # fetch_messages stays — MESSAGE_CONTENT affects content field but action works
        assert "fetch_messages" in actions

    def test_allowlist_intersects_with_intents(self):
        """Allowlist can only narrow — not re-enable intent-gated actions."""
        caps = {"detected": True, "has_members_intent": False, "has_message_content": True}
        allowlist = ["list_guilds", "search_members", "fetch_messages"]
        actions = _available_actions(caps, allowlist)
        # search_members gated by intent → stripped even though allowlisted;
        # result stays in canonical order regardless of allowlist order
        assert actions == ["list_guilds", "fetch_messages"]


# ---------------------------------------------------------------------------
# Dynamic schema build (integration of intents + config)
# ---------------------------------------------------------------------------

class TestDynamicSchema:
    def setup_method(self):
        _reset_capability_cache()

    def teardown_method(self):
        _reset_capability_cache()

    @patch("tools.discord_tool._discord_request")
    def test_no_token_returns_none(self, mock_req, monkeypatch):
        monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
        assert get_dynamic_schema_core() is None
        assert get_dynamic_schema_admin() is None
        mock_req.assert_not_called()


    @patch("tools.discord_tool._discord_request")
    def test_no_members_intent_hides_search_members_from_core(
        self, mock_req, monkeypatch,
    ):
        """search_members is a core action gated by GUILD_MEMBERS intent."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.return_value = {"flags": 1 << 18}  # only MESSAGE_CONTENT
        # Warm the capability cache — schema builds are non-blocking and use
        # the permissive default until detection has completed (background
        # thread + disk cache); filtering applies once caps are known.
        import tools.discord_tool as dt
        dt._capability_cache["tok"] = _fetch_capabilities("tok")
        schema = get_dynamic_schema_core()
        actions = schema["parameters"]["properties"]["action"]["enum"]
        assert "search_members" not in actions

    @patch("tools.discord_tool._discord_request")
    def test_config_allowlist_narrows_admin_schema(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,list_channels"}},
        )
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        schema = get_dynamic_schema_admin()
        actions = schema["parameters"]["properties"]["action"]["enum"]
        assert actions == ["list_guilds", "list_channels"]

    @patch("tools.discord_tool._discord_request")
    def test_empty_allowlist_with_valid_values_hides_tools(self, mock_req, monkeypatch):
        """If the allowlist resolves to zero valid actions (e.g. all names
        were typos), get_dynamic_schema returns None so the tool is dropped."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "typo_one,typo_two"}},
        )
        mock_req.return_value = {"flags": (1 << 14) | (1 << 18)}
        assert get_dynamic_schema_core() is None
        assert get_dynamic_schema_admin() is None


# ---------------------------------------------------------------------------
# Runtime allowlist enforcement (defense in depth — schema already filtered)
# ---------------------------------------------------------------------------

class TestRuntimeAllowlistEnforcement:
    @patch("tools.discord_tool._discord_request")
    def test_denied_action_blocked_at_runtime(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds"}},
        )
        result = json.loads(discord_admin_handler(action="add_role", guild_id="1", user_id="2", role_id="3"))
        assert "error" in result
        assert "disabled by config" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_allowed_action_proceeds(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds"}},
        )
        mock_req.return_value = []
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "guilds" in result


# ---------------------------------------------------------------------------
# 403 enrichment
# ---------------------------------------------------------------------------

class Test403Enrichment:
    @patch("tools.discord_tool._discord_request")
    def test_403_in_runtime_is_enriched(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.side_effect = DiscordAPIError(403, '{"message":"Missing Permissions"}')
        result = json.loads(discord_admin_handler(
            action="add_role", guild_id="1", user_id="2", role_id="3",
        ))
        assert "error" in result
        assert "MANAGE_ROLES" in result["error"]
        assert "Missing Permissions" in result["error"]  # Raw body preserved

    @patch("tools.discord_tool._discord_request")
    def test_non_403_errors_are_not_enriched(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.side_effect = DiscordAPIError(500, "server error")
        result = json.loads(discord_admin_handler(action="list_guilds"))
        assert "500" in result["error"]
        assert "MANAGE_ROLES" not in result["error"]


# ---------------------------------------------------------------------------
# model_tools integration — dynamic schema replaces static
# ---------------------------------------------------------------------------

class TestModelToolsIntegration:
    def setup_method(self):
        _reset_capability_cache()
        from tools.schemas import _clear_tool_defs_cache
        from tools.registry import invalidate_check_fn_cache
        _clear_tool_defs_cache()
        invalidate_check_fn_cache()

    def teardown_method(self):
        _reset_capability_cache()
        from tools.schemas import _clear_tool_defs_cache
        from tools.registry import invalidate_check_fn_cache
        _clear_tool_defs_cache()
        invalidate_check_fn_cache()

    @patch("tools.discord_tool._discord_request")
    def test_discord_admin_schema_rebuilt_by_get_tool_definitions(
        self, mock_req, monkeypatch,
    ):
        """When tools.schemas.get_tool_definitions runs with discord_admin
        available, it should replace the static schema with the dynamic one."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": "list_guilds,server_info"}},
        )
        # Bot without GUILD_MEMBERS intent
        mock_req.return_value = {"flags": 0}

        from tools.schemas import get_tool_definitions
        # skip_tool_search_assembly: this test exercises the dynamic schema
        # rebuild; under tiered disclosure the discord tools defer behind the
        # bridge, but the rebuilt schema is what tool_describe serves.
        tools = get_tool_definitions(enabled_toolsets=["hermes-discord"], quiet_mode=True,
                                     skip_tool_search_assembly=True)
        discord_admin_tool = next(
            (t for t in tools if t.get("function", {}).get("name") == "discord_admin"),
            None,
        )
        assert discord_admin_tool is not None, "discord_admin should be in the schema"
        actions = discord_admin_tool["function"]["parameters"]["properties"]["action"]["enum"]
        assert actions == ["list_guilds", "server_info"]


# ---------------------------------------------------------------------------
# Snowflake ID validation
# ---------------------------------------------------------------------------

class TestSnowflakeValidation:
    """Regression tests for Discord snowflake ID validation (issue #36652)."""

    def test_valid_snowflake_accepted(self):
        """Numeric strings of 1-20 digits should pass validation."""
        from tools.discord_tool import _validate_snowflake
        # Should not raise
        _validate_snowflake("123456789012345678", "channel_id")
        _validate_snowflake("1", "id")
        _validate_snowflake("99999999999999999999", "id")  # 20 digits

    def test_empty_string_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("", "channel_id")

    def test_slash_in_id_rejected(self):
        """IDs containing '/' could cause path traversal."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("123/456", "channel_id")

    def test_question_mark_rejected(self):
        """IDs containing '?' could inject query parameters."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord guild_id"):
            _validate_snowflake("123?evil=true", "guild_id")

    def test_letters_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord message_id"):
            _validate_snowflake("abc123", "message_id")

    def test_fullwidth_unicode_digits_rejected(self):
        """Unicode decimal digits match ``\\d`` in Python but are not ASCII snowflakes."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("１２３", "channel_id")

    def test_trailing_newline_rejected(self):
        """``$`` matches before a final newline; validation must anchor the whole string."""
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord channel_id"):
            _validate_snowflake("123\n", "channel_id")

    def test_too_long_rejected(self):
        from tools.discord_tool import _validate_snowflake
        with pytest.raises(ValueError, match="Invalid Discord user_id"):
            _validate_snowflake("1" * 21, "user_id")  # 21 digits

    @patch("tools.discord_tool._discord_request")
    def test_invalid_guild_id_returns_error(self, mock_req, monkeypatch):
        """Invalid IDs should return a JSON error, not crash."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(action="server_info", guild_id="../../etc")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord guild_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_invalid_channel_id_in_fetch_messages(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_core(action="fetch_messages", channel_id="bad?id=1")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord channel_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_invalid_message_id_in_delete(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(
            action="delete_message", channel_id="123456789", message_id="../secret")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord message_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_fullwidth_digit_guild_id_returns_error_without_request(self, mock_req, monkeypatch):
        """A full-width digit guild_id must fail validation before any HTTP call."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = discord_admin_handler(action="server_info", guild_id="１２３４５")
        data = json.loads(result)
        assert "error" in data
        assert "Invalid Discord guild_id" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_valid_ids_pass_through(self, mock_req, monkeypatch):
        """Valid snowflake IDs should reach the API call."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "123456789", "name": "test", "type": 0}
        result = discord_admin_handler(action="channel_info", channel_id="123456789")
        data = json.loads(result)
        assert "error" not in data
        mock_req.assert_called_once()

    @pytest.mark.parametrize("action, kwargs, field", [
        ("create_thread", {"name": "t", "message_id": "1/../2"}, "message_id"),
        ("fetch_messages", {"before": "1?x=y"}, "before"),
        ("fetch_messages", {"after": "１２３"}, "after"),
    ])
    @patch("tools.discord_tool._discord_request")
    def test_invalid_optional_id_returns_error_without_request(
            self, mock_req, monkeypatch, action, kwargs, field):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        data = json.loads(discord_core(action=action, channel_id="11", **kwargs))
        assert f"Invalid Discord {field}" in data["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_valid_pagination_ids_reach_request(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = []
        data = json.loads(discord_core(
            action="fetch_messages", channel_id="11", before="1001", after="999"))
        assert "error" not in data
        assert mock_req.call_args.kwargs["params"] == {"limit": "50", "before": "1001", "after": "999"}

# ---------------------------------------------------------------------------
# Actions: channel / role / server management (create_role, edit_channel*, ...)
# ---------------------------------------------------------------------------

class TestCreateRole:
    @patch("tools.discord_tool._discord_request")
    def test_default_call_omits_unset_booleans(self, mock_req, monkeypatch):
        """hoist/mentionable must not be sent as null — Discord answers 400."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "900", "name": "R"}
        result = json.loads(discord_admin_handler(action="create_role", guild_id="1", name="R"))
        assert result["success"] is True
        body = mock_req.call_args.kwargs["body"]
        assert body == {"name": "R"}
        assert "hoist" not in body
        assert "mentionable" not in body

    @patch("tools.discord_tool._discord_request")
    def test_provided_booleans_and_color_are_sent(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "901", "name": "R"}
        result = json.loads(discord_admin_handler(
            action="create_role", guild_id="1", name="R",
            hoist=True, mentionable=False, color="#FF5733"))
        assert result["success"] is True
        assert mock_req.call_args.kwargs["body"] == {
            "name": "R", "hoist": True, "mentionable": False, "color": 0xFF5733}


class TestEditChannelPermissions:
    @patch("tools.discord_tool._discord_request")
    def test_neither_allow_nor_deny_is_refused(self, mock_req, monkeypatch):
        """Default call must not reset an existing overwrite to no permissions."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(
            action="edit_channel_permissions", channel_id="1", overwrite_id="2"))
        assert result["success"] is False
        assert "allow" in result["error"] and "deny" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_omitted_side_keeps_existing_value(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {
            "permission_overwrites": [{"id": "2", "type": 0, "allow": "0", "deny": "1024"}]}
        result = json.loads(discord_admin_handler(
            action="edit_channel_permissions", channel_id="1", overwrite_id="2",
            deny="VIEW_CHANNEL"))
        assert result["success"] is True
        assert [c.args[0] for c in mock_req.call_args_list] == ["GET", "PUT"]
        assert mock_req.call_args_list[1].args[1] == "/channels/1/permissions/2"
        # VIEW_CHANNEL=0x400 allowed, existing deny (READ_MESSAGE_HISTORY=1024) untouched
        assert mock_req.call_args_list[1].kwargs["body"] == {
            "allow": "0", "deny": "1024", "type": 0}

    @patch("tools.discord_tool._discord_request")
    def test_both_sides_sent_without_extra_lookup(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {}
        result = json.loads(discord_admin_handler(
            action="edit_channel_permissions", channel_id="1", overwrite_id="2",
            allow="VIEW_CHANNEL", deny="SEND_MESSAGES"))
        assert result["success"] is True
        assert mock_req.call_count == 1
        assert mock_req.call_args.kwargs["body"] == {"allow": "1024", "deny": "2048", "type": 0}

    @patch("tools.discord_tool._discord_request")
    def test_missing_overwrite_defaults_side_to_zero(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"permission_overwrites": []}
        result = json.loads(discord_admin_handler(
            action="edit_channel_permissions", channel_id="1", overwrite_id="2",
            allow="VIEW_CHANNEL"))
        assert result["success"] is True
        assert mock_req.call_args_list[1].kwargs["body"] == {
            "allow": "1024", "deny": "0", "type": 0}

    @patch("tools.discord_tool._discord_request")
    def test_unknown_permission_name_is_rejected(self, mock_req, monkeypatch):
        """A typo must fail loudly instead of answering success: true."""
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(
            action="edit_channel_permissions", channel_id="1", overwrite_id="2",
            deny="SEND_MESSGES"))
        assert result["success"] is False
        assert "SEND_MESSGES" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_every_unknown_name_is_reported(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(
            action="edit_channel_permissions", channel_id="1", overwrite_id="2",
            allow="VIEW_CHANEL", deny="SEND_MESSGES"))
        assert result["success"] is False
        assert "VIEW_CHANEL" in result["error"]
        assert "SEND_MESSGES" in result["error"]
        mock_req.assert_not_called()


class TestCreateChannel:
    @patch("tools.discord_tool._discord_request")
    def test_text_channel_with_topic(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "300", "name": "general", "type": 0}
        result = json.loads(discord_admin_handler(
            action="create_channel", guild_id="1", name="general", topic="Hi"))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "POST", "/guilds/1/channels", "tok",
            body={"name": "general", "type": 0, "topic": "Hi"})

    @patch("tools.discord_tool._discord_request")
    def test_unknown_channel_type_is_rejected(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(
            action="create_channel", guild_id="1", name="x", channel_type="stageish"))
        assert result["success"] is False
        assert "stageish" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_topic_rejected_on_voice_channel(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(
            action="create_channel", guild_id="1", name="voice",
            channel_type="voice", topic="Hi"))
        assert result["success"] is False
        assert "topic" in result["error"]
        mock_req.assert_not_called()

    def test_channel_type_table_matches_names(self):
        from tools.discord_tool import _CHANNEL_TYPES, _CHANNEL_TYPE_NAMES
        assert set(_CHANNEL_TYPES) == {"text", "voice", "category", "announcement", "forum"}
        assert all(_CHANNEL_TYPE_NAMES[tid] == name for name, tid in _CHANNEL_TYPES.items())


class TestEditChannel:
    @patch("tools.discord_tool._discord_request")
    def test_only_provided_fields_are_sent(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "300", "name": "renamed"}
        result = json.loads(discord_admin_handler(
            action="edit_channel", channel_id="300", name="renamed"))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/channels/300", "tok", body={"name": "renamed"})

    @patch("tools.discord_tool._discord_request")
    def test_no_fields_is_an_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(action="edit_channel", channel_id="300"))
        assert result["success"] is False
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_topic_rejected_on_voice_channel(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "300", "type": 2}
        result = json.loads(discord_admin_handler(
            action="edit_channel", channel_id="300", topic="Hi"))
        assert result["success"] is False
        assert "topic" in result["error"]
        mock_req.assert_called_once_with("GET", "/channels/300", "tok")

    @patch("tools.discord_tool._discord_request")
    def test_topic_sent_on_text_channel(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.side_effect = [{"id": "300", "type": 0}, {"id": "300", "name": "general"}]
        result = json.loads(discord_admin_handler(
            action="edit_channel", channel_id="300", topic="Hi"))
        assert result["success"] is True
        assert [c.args[0] for c in mock_req.call_args_list] == ["GET", "PATCH"]
        assert mock_req.call_args_list[1].kwargs["body"] == {"topic": "Hi"}


class TestDeleteChannel:
    @patch("tools.discord_tool._discord_request")
    def test_delete_channel(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = None
        result = json.loads(discord_admin_handler(action="delete_channel", channel_id="300"))
        assert result["success"] is True
        mock_req.assert_called_once_with("DELETE", "/channels/300", "tok")


class TestEditRole:
    @patch("tools.discord_tool._discord_request")
    def test_only_provided_fields_are_sent(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"id": "7", "name": "renamed"}
        result = json.loads(discord_admin_handler(
            action="edit_role", guild_id="1", role_id="7", name="renamed", hoist=True))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/guilds/1/roles/7", "tok", body={"name": "renamed", "hoist": True})

    @patch("tools.discord_tool._discord_request")
    def test_no_fields_is_an_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(action="edit_role", guild_id="1", role_id="7"))
        assert result["success"] is False
        mock_req.assert_not_called()


class TestEditServer:
    @patch("tools.discord_tool._discord_request")
    def test_only_provided_fields_are_sent(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        mock_req.return_value = {"name": "New Name"}
        result = json.loads(discord_admin_handler(
            action="edit_server", guild_id="1", verification_level=2))
        assert result["success"] is True
        mock_req.assert_called_once_with(
            "PATCH", "/guilds/1", "tok", body={"verification_level": 2})

    @patch("tools.discord_tool._discord_request")
    def test_no_fields_is_an_error(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(action="edit_server", guild_id="1"))
        assert result["success"] is False
        mock_req.assert_not_called()


class TestEditRole403Hint:
    @patch("tools.discord_tool._discord_request")
    def test_hint_does_not_repeat_itself(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"discord": {"server_actions": ""}},
        )
        mock_req.side_effect = DiscordAPIError(403, '{"message":"Missing Permissions"}')
        result = json.loads(discord_admin_handler(
            action="edit_role", guild_id="1", role_id="7", name="x"))
        hint = result["error"]
        assert "MANAGE_ROLES" in hint
        assert hint.count("highest role") == 1

# ---------------------------------------------------------------------------
# Permission flag table — bit positions frozen against the Discord docs
# ---------------------------------------------------------------------------

_PERMISSION_FLAG_CASES = [
    ("CREATE_INSTANT_INVITE", 1 << 0),
    ("KICK_MEMBERS", 1 << 1),
    ("BAN_MEMBERS", 1 << 2),
    ("ADMINISTRATOR", 1 << 3),
    ("MANAGE_CHANNELS", 1 << 4),
    ("MANAGE_GUILD", 1 << 5),
    ("ADD_REACTIONS", 1 << 6),
    ("VIEW_AUDIT_LOG", 1 << 7),
    ("PRIORITY_SPEAKER", 1 << 8),
    ("STREAM", 1 << 9),
    ("VIEW_CHANNEL", 1 << 10),
    ("SEND_MESSAGES", 1 << 11),
    ("SEND_TTS_MESSAGES", 1 << 12),
    ("MANAGE_MESSAGES", 1 << 13),
    ("EMBED_LINKS", 1 << 14),
    ("ATTACH_FILES", 1 << 15),
    ("READ_MESSAGE_HISTORY", 1 << 16),
    ("MENTION_EVERYONE", 1 << 17),
    ("USE_EXTERNAL_EMOJIS", 1 << 18),
    ("VIEW_GUILD_INSIGHTS", 1 << 19),
    ("CONNECT", 1 << 20),
    ("SPEAK", 1 << 21),
    ("MUTE_MEMBERS", 1 << 22),
    ("DEAFEN_MEMBERS", 1 << 23),
    ("MOVE_MEMBERS", 1 << 24),
    ("USE_VAD", 1 << 25),
    ("CHANGE_NICKNAME", 1 << 26),
    ("MANAGE_NICKNAMES", 1 << 27),
    ("MANAGE_ROLES", 1 << 28),
    ("MANAGE_WEBHOOKS", 1 << 29),
    ("MANAGE_EMOJIS_AND_STICKERS", 1 << 30),
    ("USE_APPLICATION_COMMANDS", 1 << 31),
    ("REQUEST_TO_SPEAK", 1 << 32),
    ("MANAGE_EVENTS", 1 << 33),
    ("MANAGE_THREADS", 1 << 34),
    ("CREATE_PUBLIC_THREADS", 1 << 35),
    ("CREATE_PRIVATE_THREADS", 1 << 36),
    ("USE_EXTERNAL_STICKERS", 1 << 37),
    ("SEND_MESSAGES_IN_THREADS", 1 << 38),
    ("USE_EMBEDDED_ACTIVITIES", 1 << 39),
    ("MODERATE_MEMBERS", 1 << 40),
    ("VIEW_CREATOR_MONETIZATION_ANALYTICS", 1 << 41),
    ("USE_SOUNDBOARD", 1 << 42),
    ("CREATE_EXPRESSIONS", 1 << 43),
    ("CREATE_EVENTS", 1 << 44),
    ("USE_EXTERNAL_SOUNDS", 1 << 45),
    ("SEND_VOICE_MESSAGES", 1 << 46),
    # 1 << 47 is unassigned in the Discord permission list.
    ("SET_VOICE_CHANNEL_STATUS", 1 << 48),
    ("SEND_POLLS", 1 << 49),
    ("USE_EXTERNAL_APPS", 1 << 50),
    ("PIN_MESSAGES", 1 << 51),
    ("BYPASS_SLOWMODE", 1 << 52),
]


class TestPermissionFlagTable:
    """`_PERMISSION_FLAGS` silently writes whichever bit it maps a name to.
    A wrong constant grants/revokes the wrong permission, so every entry is
    pinned here (discord.py Permissions uses the same values)."""

    @pytest.mark.parametrize("name, bit", _PERMISSION_FLAG_CASES)
    def test_flag_bit_matches_discord(self, name, bit):
        from tools.discord_tool import _PERMISSION_FLAGS
        assert _PERMISSION_FLAGS[name] == bit

    def test_flag_table_is_exactly_the_frozen_set(self):
        from tools.discord_tool import _PERMISSION_FLAGS
        assert set(_PERMISSION_FLAGS) == {name for name, _ in _PERMISSION_FLAG_CASES}

    def test_table_reaches_the_highest_defined_bit(self):
        """A table that stops early answers "Unknown permission name" for a real
        permission — the caller silently loses the capability."""
        from tools.discord_tool import _MAX_PERMISSION_BIT, _PERMISSION_FLAGS
        assert max(bit.bit_length() - 1 for bit in _PERMISSION_FLAGS.values()) == _MAX_PERMISSION_BIT

    def test_parse_permission_flags_knows_the_high_bits(self):
        from tools.discord_tool import _parse_permission_flags
        value, unknown = _parse_permission_flags("PIN_MESSAGES,CREATE_EVENTS")
        assert unknown == []
        assert value == (1 << 51) | (1 << 44)


class TestRoleColorValidation:
    """`color` is advertised as #RRGGBB. Anything else must come back as an error
    naming the format, not as a base-16 ValueError through the generic handler."""

    @pytest.mark.parametrize("color, expected", [
        ("#FF5733", 0xFF5733),
        ("FF5733", 0xFF5733),
        ("#f0f", 0xFF00FF),
        ("  #00FF00  ", 0x00FF00),
    ])
    def test_valid_colors_become_decimal(self, color, expected):
        from tools.discord_tool import _parse_color
        value, error = _parse_color(color)
        assert error is None
        assert value == expected

    @pytest.mark.parametrize("color", ["#GGG", "rgb(1,2,3)", "red", "#12", "#1234567", "#"]) 
    def test_invalid_colors_return_a_message(self, color):
        from tools.discord_tool import _parse_color
        value, error = _parse_color(color)
        assert value is None
        assert error is not None and "#RRGGBB" in error

    @patch("tools.discord_tool._discord_request")
    def test_create_role_refuses_a_bad_color_before_the_request(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(
            action="create_role", guild_id="1", name="R", color="rouge"))
        assert result["success"] is False
        assert "#RRGGBB" in result["error"]
        mock_req.assert_not_called()

    @patch("tools.discord_tool._discord_request")
    def test_edit_role_refuses_a_bad_color_before_the_request(self, mock_req, monkeypatch):
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "tok")
        result = json.loads(discord_admin_handler(
            action="edit_role", guild_id="1", role_id="7", color="#12"))
        assert result["success"] is False
        assert "#RRGGBB" in result["error"]
        mock_req.assert_not_called()

