"""Tests for per-user memory scoping via user_id threading.

Verifies that gateway user_id flows from AIAgent -> MemoryManager -> plugins,
so each gateway user gets their own memory bucket instead of sharing a static one.
"""

import json
from unittest.mock import MagicMock, patch

from agent.memory_provider import MemoryProvider
from agent.memory_manager import MemoryManager

# ---------------------------------------------------------------------------
# Concrete test provider that records init kwargs
# ---------------------------------------------------------------------------

class RecordingProvider(MemoryProvider):
    """Minimal provider that records what initialize() receives."""

    def __init__(self, name="recording"):
        self._name = name
        self._init_kwargs = {}
        self._init_session_id = None

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        self._init_session_id = session_id
        self._init_kwargs = dict(kwargs)

    def system_prompt_block(self) -> str:
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        return ""

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        pass

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, tool_name, args, **kwargs):
        return json.dumps({})

    def shutdown(self):
        pass

# ---------------------------------------------------------------------------
# MemoryManager user_id threading tests
# ---------------------------------------------------------------------------

class TestMemoryManagerUserIdThreading:
    """Verify user_id reaches providers via initialize_all."""

    def test_no_user_id_when_cli(self):
        """CLI sessions should not have user_id in kwargs."""
        mgr = MemoryManager()
        p = RecordingProvider()
        mgr.add_provider(p)

        mgr.initialize_all(
            session_id="sess-456",
            platform="cli",
        )

        assert "user_id" not in p._init_kwargs
        assert p._init_kwargs.get("platform") == "cli"

    def test_multiple_providers_all_receive_user_id(self):
        mgr = MemoryManager()
        # Use one provider named "builtin" (always accepted) and one external
        p1 = RecordingProvider("builtin")
        p2 = RecordingProvider("external")
        mgr.add_provider(p1)
        mgr.add_provider(p2)

        mgr.initialize_all(
            session_id="sess-multi",
            platform="slack",
            user_id="slack_U12345",
        )

        assert p1._init_kwargs.get("user_id") == "slack_U12345"
        assert p1._init_kwargs.get("platform") == "slack"
        assert p2._init_kwargs.get("user_id") == "slack_U12345"
        assert p2._init_kwargs.get("platform") == "slack"

    def test_session_title_provenance_and_cwd_reach_provider(self, tmp_path):
        from run_agent import AIAgent

        provider = RecordingProvider()
        session_db = MagicMock()
        session_db.get_session_title.return_value = "Generated title"
        session_db.get_session_title_source.return_value = "llm"

        with patch(
            "tools.schemas.get_tool_definitions",
            return_value=[],
        ), patch(
            "tools.schemas.check_toolset_requirements",
            return_value={},
        ), patch(
            "agent.process_bootstrap.OpenAI",
        ), patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"memory": {"provider": "recording"}},
        ), patch(
            "plugins.memory.load_memory_provider",
            return_value=provider,
        ):
            agent = AIAgent(
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                platform="telegram",
                session_id="session-with-title",
                session_db=session_db,
                gateway_session_key="agent:main:telegram:dm:42",
                cwd=str(tmp_path),
            )

        assert provider._init_kwargs["session_title"] == "Generated title"
        assert provider._init_kwargs["session_title_source"] == "llm"
        assert (
            provider._init_kwargs["gateway_session_key"]
            == "agent:main:telegram:dm:42"
        )
        assert provider._init_kwargs["cwd"] == str(tmp_path)
        agent.close()



# ---------------------------------------------------------------------------
# Access groups: what initialize() is told about the turn's group, on every agent build
# ---------------------------------------------------------------------------

def _built_provider(platform="discord", gateway_session_key="agent:main:discord:group:222"):
    """A real AIAgent build with a recording provider named ``recording`` as memory.provider."""
    from run_agent import AIAgent

    provider = RecordingProvider()
    with patch("tools.schemas.get_tool_definitions", return_value=[]), patch(
        "tools.schemas.check_toolset_requirements", return_value={}
    ), patch("agent.process_bootstrap.OpenAI"), patch(
        "hermes_cli.config.load_config_readonly", return_value={"memory": {"provider": "recording"}}
    ), patch("plugins.memory.load_memory_provider", return_value=provider):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, platform=platform, session_id="s-access",
                        gateway_session_key=gateway_session_key)
    agent.close()
    return provider._init_kwargs


ACCESS_KEYS = ("scope_id", "access_group", "access_group_restricted", "access_fields", "restricted_profile")


def test_initialize_always_gets_the_access_group_values_even_when_unset():
    kwargs = _built_provider(platform="cli", gateway_session_key=None)
    assert {key: kwargs[key] for key in ACCESS_KEYS} == {
        "scope_id": None, "access_group": None, "access_group_restricted": False, "access_fields": {},
        "restricted_profile": False}


def _governed_turn(monkeypatch, *, schema_home=None):
    """A turn of group ``members`` whose fields name ``recording`` (and another plugin); the
    ``recording`` schema registered from *schema_home* (default: this home)."""
    from gateway import access_groups
    from hermes_cli import access_fields
    from hermes_cli.profiles import get_active_profile_name
    from hermes_constants import get_hermes_home, hermes_home_key

    monkeypatch.setattr(access_fields, "_schemas", {})
    monkeypatch.setattr(access_fields, "_holders", {})
    access_fields.register("recording", {"tenant": {"type": "str"}, "key": {"type": "env_name"},
                                         "read": {"type": "list"}},
                           holder=hermes_home_key(schema_home or get_hermes_home()))
    access = access_groups.AccessContext(
        platform="discord", scope_id="111", group="members", profile="members", restricted=True,
        fields={"recording": {"tenant": "acme", "key": "KB_KEY_111_MEMBERS", "read": ["acme:k"]},
                "other": {"token": "OTHER_KEY"}})
    monkeypatch.setattr(access_groups, "current_access", lambda: access)
    monkeypatch.setattr(access_groups, "restricted_profiles", lambda runner=None: frozenset({get_active_profile_name()}))
    return access


def test_initialize_gets_the_turns_group_and_only_its_own_fields(monkeypatch):
    access = _governed_turn(monkeypatch)
    kwargs = _built_provider()
    assert {key: kwargs[key] for key in ACCESS_KEYS} == {
        "scope_id": "111", "access_group": "members", "access_group_restricted": True,
        "access_fields": {"tenant": "acme", "key": "KB_KEY_111_MEMBERS", "read": ["acme:k"]},
        "restricted_profile": True}
    kwargs["access_fields"]["read"].append("other:k")
    assert access.fields_for("recording")["read"] == ["acme:k"]


def test_fields_reach_a_provider_only_against_the_schema_it_registered_in_this_profile(monkeypatch, tmp_path):
    """Another profile's newer plugin registering the schema does not make this profile's provider,
    which registered none, receive fields it cannot honour."""
    _governed_turn(monkeypatch, schema_home=tmp_path / "other-profile")
    kwargs = _built_provider()
    assert (kwargs["access_group"], kwargs["access_fields"], kwargs["restricted_profile"]) == ("members", {}, True)


def test_restricted_profile_reaches_builds_outside_a_gateway_turn(monkeypatch):
    """A CLI, cron or fork build in a profile a restricted group runs in: no group, but restricted."""
    from gateway import access_groups
    from hermes_cli.profiles import get_active_profile_name

    monkeypatch.setattr(access_groups, "restricted_profiles", lambda runner=None: frozenset({get_active_profile_name()}))
    kwargs = _built_provider(platform="cli", gateway_session_key=None)
    assert (kwargs["access_group"], kwargs["access_fields"], kwargs["restricted_profile"]) == (None, {}, True)


def test_an_unreadable_restriction_reads_as_restricted(monkeypatch):
    from gateway import access_groups

    def broken(runner=None):
        raise OSError("table unreadable")

    monkeypatch.setattr(access_groups, "restricted_profiles", broken)
    assert _built_provider(platform="cli", gateway_session_key=None)["restricted_profile"] is True
