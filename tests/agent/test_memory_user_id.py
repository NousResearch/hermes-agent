"""Tests for per-user memory scoping via user_id threading.

Verifies that gateway user_id flows from AIAgent -> MemoryManager -> plugins,
so each gateway user gets their own memory bucket instead of sharing a static one.
"""

import json
from unittest.mock import MagicMock, patch

from agent.memory_provider import MemoryProvider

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
# AIAgent -> provider init kwargs
# ---------------------------------------------------------------------------

class TestMemoryManagerUserIdThreading:
    """Verify the session's identity reaches the provider's initialize()."""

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
                thread_id="800", parent_chat_id="700",
                cwd=str(tmp_path),
            )

        assert provider._init_kwargs["session_title"] == "Generated title"
        assert provider._init_kwargs["session_title_source"] == "llm"
        assert (
            provider._init_kwargs["gateway_session_key"]
            == "agent:main:telegram:dm:42"
        )
        assert provider._init_kwargs["cwd"] == str(tmp_path)
        # A thread's parent channel reaches providers, so channel memory can span its threads.
        assert (provider._init_kwargs["thread_id"], provider._init_kwargs["parent_chat_id"]) == ("800", "700")
        agent.close()
