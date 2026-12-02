"""Cron dotenv reload must expose newly available tools (#82912)."""

import contextlib
import os
from unittest.mock import MagicMock, patch

from tests.cron.test_scheduler import _run_owned_job
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import close_storage_handles as close_storage_handles
from tools import schemas as tool_schemas


_RUNTIME = {
    "api_key": "test-key",
    "base_url": "https://example.invalid/v1",
    "provider": "openrouter",
    "api_mode": "chat_completions",
}


def test_tool_definitions_cache_is_cleared_after_dotenv_reload(tmp_path, monkeypatch):
    """A routed cron run refreshes its toolset and leaves a sibling's verdict in place."""
    from agent.secret_scope import get_secret, reset_multiplex_context, set_multiplex_context
    from gateway.run import _profile_runtime_scope
    from tools import web_tools
    from tools.registry import get_cached_check_fn_result, invalidate_check_fn_cache

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    cron_home = tmp_path / "profiles" / "cron"
    sibling = tmp_path / "profiles" / "sibling"
    for home in (cron_home, sibling):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(
            "model:\n  default: gpt-4o-mini-cron-test\nweb:\n  backend: tavily\n",
            encoding="utf-8",
        )
    sibling_env = sibling / ".env"
    sibling_env.write_text("TAVILY_API_KEY=sibling-test-key\n", encoding="utf-8")
    web_names = {"web_search", "web_extract"}
    file_names = {"patch", "read_file", "search_files", "write_file"}

    def available_tools():
        return {tool["function"]["name"] for tool in tool_schemas.get_tool_definitions(
            enabled_toolsets=["web", "file"], quiet_mode=True,
        )}

    # Keep the test independent of packages or credentials installed on
    # the developer machine. Tavily remains the only availability signal.
    def tavily_only_backend_available(backend):
        return backend == "tavily" and bool(get_secret("TAVILY_API_KEY"))

    invalidate_check_fn_cache()
    tool_schemas._clear_tool_defs_cache()
    with contextlib.ExitStack() as cleanup, patch.object(
        web_tools,
        "_is_backend_available",
        side_effect=tavily_only_backend_available,
    ), patch(
        "agent.web_search_registry.get_active_search_provider",
        return_value=None,
    ), patch(
        "agent.web_search_registry.get_active_extract_provider",
        return_value=None,
    ):
        cleanup.callback(invalidate_check_fn_cache)
        cleanup.callback(tool_schemas._clear_tool_defs_cache)
        cleanup.callback(reset_multiplex_context, set_multiplex_context(True))
        with _profile_runtime_scope(cron_home):
            stale_names = available_tools()
            assert not web_names & stale_names
            assert file_names <= stale_names
        with _profile_runtime_scope(sibling):
            assert web_names | file_names <= available_tools()
            assert get_cached_check_fn_result(web_tools.check_web_api_key) is True
        (cron_home / ".env").write_text("TAVILY_API_KEY=cron-test-key\n", encoding="utf-8")
        sibling_env.write_text("# no Tavily key\n", encoding="utf-8")

        created_agents = []

        def build_agent(**kwargs):
            agent = MagicMock()
            agent.tools = tool_schemas.get_tool_definitions(
                enabled_toolsets=kwargs["enabled_toolsets"],
                disabled_toolsets=kwargs["disabled_toolsets"],
                quiet_mode=kwargs["quiet_mode"],
            )

            def finish_conversation(*_args, **_kwargs):
                reply = {"role": "assistant", "content": "ok"}
                seed_messages(kwargs["persistence"], kwargs["session_id"], reply)
                return {"final_response": reply["content"], "completed": True, "messages": [reply]}

            agent.run_conversation.side_effect = finish_conversation
            created_agents.append(agent)
            return agent

        job = {
            "id": "cache-clear-job",
            "name": "cache test",
            "prompt": "hi",
            "enabled_toolsets": ["web", "file"],
        }
        with (
            patch("cron.scheduler._resolve_delivery_target", return_value=None),
            patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=_RUNTIME),
            patch("run_agent.AIAgent", side_effect=build_agent) as mock_agent_cls,
        ):
            success, _, _, error = _run_owned_job(job, cron_home)

        assert "TAVILY_API_KEY" not in os.environ
        with _profile_runtime_scope(sibling):
            assert get_secret("TAVILY_API_KEY") is None
            assert get_cached_check_fn_result(web_tools.check_web_api_key) is True
            assert web_names | file_names <= available_tools()

    assert success is True
    assert error is None
    mock_agent_cls.assert_called_once()
    assert len(created_agents) == 1
    tool_names = {tool["function"]["name"] for tool in created_agents[0].tools}
    assert web_names | file_names <= tool_names
