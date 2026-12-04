"""Unit tests for run_agent.py (AIAgent).

Tests cover pure functions, state/structure methods, and conversation loop
pieces. The OpenAI client and tool loading are mocked so no network calls
are made.
"""

import io
import json
import logging
import threading
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from agent.codex_responses_adapter import _normalize_codex_response

import run_agent
from run_agent import AIAgent
from agent.error_classifier import FailoverReason
from agent.memory_manager import MemoryManager
from agent.prompt_builder import DEFAULT_AGENT_IDENTITY
from tui_gateway import server as tui_server


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_tool_defs(*names: str) -> list:
    """Build minimal tool definition list accepted by AIAgent.__init__."""
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def test_is_destructive_command_treats_cp_as_mutating():
    from agent.tool_dispatch_helpers import _is_destructive_command
    assert _is_destructive_command("cp .env.local .env") is True






@pytest.fixture(autouse=True)
def _mock_plugin_discovery(monkeypatch):
    # Tool definitions are supplied by these unit fixtures. Scanning every
    # bundled plugin again for each isolated test home adds no coverage.
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)


@pytest.fixture()
def agent():
    """Minimal AIAgent with mocked OpenAI client and tool loading."""
    with (
        patch(
            "tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")
        ),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        return a


def test_persist_user_message_override_rewrites_text_turns(agent):
    messages = [{"role": "user", "content": "API-only synthetic prefix\nhello"}]
    agent._persist_user_message_idx = 0
    agent._persist_user_message_override = "hello"

    agent._apply_persist_user_message_override(messages)

    assert messages == [{"role": "user", "content": "hello"}]


def test_flush_persist_override_replaces_api_local_multimodal_note(agent):
    """A note-added multimodal API payload stores the original clean content."""
    clean_content = [
        {"type": "text", "text": "Describe this screenshot"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    api_content = [
        {"type": "text", "text": "[MODEL SWITCH NOTE]\n\nDescribe this screenshot"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    agent._session_db = MagicMock()
    agent._session_db_created = True
    agent.session_id = "session-123"
    agent._last_flushed_db_idx = 0
    agent._persist_user_message_idx = 0
    agent._persist_user_message_override = clean_content
    agent._persist_user_message_timestamp = None

    agent._flush_messages_to_session_db([{"role": "user", "content": api_content}], [])

    batch = agent._session_db.append_messages_batch.call_args.kwargs["messages"]
    assert batch[0]["content"] == "Describe this screenshot\n[screenshot]"
    assert api_content[0]["text"] == "[MODEL SWITCH NOTE]\n\nDescribe this screenshot"


def test_direct_session_db_flushes_share_marker_claim(agent):
    """A direct flush cannot interleave its marker check with `_persist_session`."""
    class _BarrierDB:
        def __init__(self):
            self.rows = []
            self.entered = threading.Event()
            self.release = threading.Event()
            self.calls = 0
            self.token_flushes = 0
            self._lock = threading.Lock()

        def flush_token_counts(self):
            self.token_flushes += 1

        def append_message(self, **kwargs):
            with self._lock:
                self.calls += 1
                first = self.calls == 1
            if first:
                self.entered.set()
                assert self.release.wait(timeout=5)
            self.rows.append(kwargs["content"])

        def append_messages_batch(self, session_id, messages, **kwargs):
            with self._lock:
                self.calls += 1
                first = self.calls == 1
            if first:
                self.entered.set()
                assert self.release.wait(timeout=5)
            for m in messages:
                self.rows.append(m["content"])
            return list(range(1, len(messages) + 1))

    db = _BarrierDB()
    agent._session_db = db
    agent._session_db_created = True
    agent.session_id = "session-123"
    agent._last_flushed_db_idx = 0
    agent._flushed_db_message_ids = set()
    agent._flushed_db_message_session_id = None
    agent._persist_user_message_idx = None
    agent._persist_user_message_override = None
    agent._persist_user_message_timestamp = None
    agent._persist_disabled = False
    agent._session_persist_lock = threading.RLock()


    message = {"role": "user", "content": "exactly once"}
    normal = threading.Thread(target=lambda: agent._persist_session([message], []))
    direct = threading.Thread(target=lambda: agent._flush_messages_to_session_db([message], []))
    normal.start()
    assert db.entered.wait(timeout=5)
    direct.start()
    # Direct flush is blocked by the agent-wide persistence lock until the
    # normal writer stamps the message's durable marker.
    assert db.calls == 1
    db.release.set()
    normal.join(timeout=5)
    direct.join(timeout=5)

    assert not normal.is_alive()
    assert not direct.is_alive()
    assert db.rows == ["exactly once"]
    assert db.token_flushes == 1


def test_malformed_memory_config_still_builds_default_store():
    """A non-mapping memory section must not leave an advertised dead tool."""
    malformed = {"memory": "not-a-mapping"}
    with (
        patch(
            "hermes_cli.config.load_config_readonly",
            return_value=malformed,
        ),
        patch(
            "tools.schemas.get_tool_definitions",
            return_value=_make_tool_defs("memory"),
        ),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-k...7890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            enabled_toolsets=["memory"],
        )

    assert agent._memory_enabled is True
    assert agent._user_profile_enabled is True
    assert agent._memory_store is not None
    assert agent._memory_store.memory_enabled is True
    assert agent._memory_store.user_profile_enabled is True


@pytest.fixture()
def agent_with_memory_tool():
    """Agent whose valid_tool_names includes 'memory'."""
    with (
        patch(
            "tools.schemas.get_tool_definitions",
            return_value=_make_tool_defs("web_search", "memory"),
        ),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-k...7890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        return a


def test_aiagent_reuses_existing_errors_log_handler():
    """Repeated AIAgent init should not accumulate duplicate errors.log handlers."""
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    error_log_path = (run_agent._hermes_home / "logs" / "errors.log").resolve()

    try:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)

        error_log_path.parent.mkdir(parents=True, exist_ok=True)
        preexisting_handler = RotatingFileHandler(
            error_log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=2,
        )
        root_logger.addHandler(preexisting_handler)

        with (
            patch(
                "tools.schemas.get_tool_definitions",
                return_value=_make_tool_defs("web_search"),
            ),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
        ):
            AIAgent(
                api_key="test-k...7890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            AIAgent(
                api_key="test-k...7890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )

        matching_handlers = [
            handler for handler in root_logger.handlers
            if isinstance(handler, RotatingFileHandler)
            and error_log_path == Path(handler.baseFilename).resolve()
        ]
        assert len(matching_handlers) == 1
    finally:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            if handler not in original_handlers:
                handler.close()
        for handler in original_handlers:
            root_logger.addHandler(handler)


class TestProviderModelNormalization:
    def test_aiagent_strips_matching_native_provider_prefix(self):
        with (
            patch(
                "tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")
            ),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
        ):
            agent = AIAgent(
                model="zai/glm-5.1",
                provider="zai",
                base_url="https://api.z.ai/api/paas/v4",
                api_key="test-key-1234567890",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )

        assert agent.model == "glm-5.1"


# ---------------------------------------------------------------------------
# Helper to build mock assistant messages (API response objects)
# ---------------------------------------------------------------------------


def _mock_assistant_msg(
    content="Hello",
    tool_calls=None,
    reasoning=None,
    reasoning_content=None,
    reasoning_details=None,
):
    """Return a SimpleNamespace mimicking an OpenAI ChatCompletionMessage."""
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    if reasoning is not None:
        msg.reasoning = reasoning
    if reasoning_content is not None:
        msg.reasoning_content = reasoning_content
    if reasoning_details is not None:
        msg.reasoning_details = reasoning_details
    return msg


def _mock_tool_call(name="web_search", arguments="{}", call_id=None):
    """Return a SimpleNamespace mimicking a tool call object."""
    return SimpleNamespace(
        id=call_id or f"call_{uuid.uuid4().hex[:8]}",
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _mock_response(
    content="Hello",
    finish_reason="stop",
    tool_calls=None,
    reasoning=None,
    reasoning_content=None,
    reasoning_details=None,
    usage=None,
):
    """Return a SimpleNamespace mimicking an OpenAI ChatCompletion response."""
    msg = _mock_assistant_msg(
        content=content,
        tool_calls=tool_calls,
        reasoning=reasoning,
        reasoning_content=reasoning_content,
        reasoning_details=reasoning_details,
    )
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    resp = SimpleNamespace(choices=[choice], model="test/model")
    if usage:
        resp.usage = SimpleNamespace(**usage)
    else:
        resp.usage = None
    return resp


# ===================================================================
# Group 1: Pure Functions
# ===================================================================


class TestHasContentAfterThinkBlock:
    def test_none_returns_false(self, agent):
        assert agent._has_content_after_think_block(None) is False


class TestStripThinkBlocks:
    def test_none_returns_empty(self, agent):
        assert agent._strip_think_blocks(None) == ""

    def test_list_content_flattened_no_crash(self, agent):
        """Anthropic-via-OpenRouter returns content as a block list.

        A raw list reaching ``re.sub`` raised ``TypeError: expected string
        or bytes-like object, got 'list'``, which the outer conversation
        loop swallowed and retried forever (infinite "preparing terminal…"
        loop). ``strip_think_blocks`` must flatten list content to visible
        text and drop reasoning blocks.
        """
        result = agent._strip_think_blocks(
            [
                {"type": "text", "text": "visible answer"},
                {"type": "thinking", "thinking": "internal reasoning"},
            ]
        )
        assert isinstance(result, str)
        assert "visible answer" in result
        assert "internal reasoning" not in result


    def test_single_block_removed(self, agent):
        result = agent._strip_think_blocks("<think>reasoning</think> answer")
        assert "reasoning" not in result
        assert "answer" in result


    # ─── Unterminated-block coverage (#8878, #9568, #10408) ──────────────
    # Reasoning models served via NIM / MiniMax M2.7 frequently drop the
    # closing tag, leaking raw reasoning into assistant content. The open
    # tag appears at a block boundary (start of text or after a newline);
    # everything from that tag to end-of-string is stripped.


    def test_mixed_case_closed_pair_stripped(self, agent):
        """Mixed-case variants <THINK>…</THINK>, <Thinking>…</Thinking> are
        handled by case-insensitive closed-pair regex, so the trailing
        content is preserved."""
        result = agent._strip_think_blocks("<THINK>upper</THINK>final")
        assert "upper" not in result
        assert "final" in result
        result = agent._strip_think_blocks("<Thinking>mixed</Thinking>final")
        assert "mixed" not in result
        assert "final" in result

    # ─── Tool-call XML block stripping (openclaw/openclaw#67318) ─────────
    # Some open models (notably Gemma variants via OpenRouter) emit
    # standalone tool-call XML inside assistant content instead of via the
    # structured `tool_calls` field. Left unstripped, raw XML leaks to
    # gateway users (Discord/Telegram/Matrix) and the CLI.


    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "before <tool_call>{x}</function_call> after",
                "before <tool_call>{x}after",
            ),
            (
                "before <function_calls>{x}</tool_calls> after",
                "before <function_calls>{x}after",
            ),
        ],
    )
    def test_mismatched_generic_tool_tags_preserve_opener_and_payload(
        self, agent, text, expected
    ):
        assert agent._strip_think_blocks(text) == expected


class TestExtractReasoning:
    def test_reasoning_field(self, agent):
        msg = _mock_assistant_msg(reasoning="thinking hard")
        assert agent._extract_reasoning(msg) == "thinking hard"

    def test_thinking_block_string_payload_still_extracted(self, agent):
        msg = _mock_assistant_msg(
            content=[{"type": "thinking", "thinking": "  block reasoning  "}]
        )
        assert agent._extract_reasoning(msg) == "block reasoning"

    def test_thinking_block_list_payload_flattened_not_crashed(self, agent):
        # Non-strict OpenAI-compatible backends (Mistral via custom provider) can
        # deliver the thinking value as a JSON array; .strip() on a list crashed
        # the whole API call with AttributeError (#106006). Flatten instead.
        msg = _mock_assistant_msg(
            content=[{"type": "thinking", "thinking": ["list-shaped reasoning", "part two"]}]
        )
        assert agent._extract_reasoning(msg) == "list-shaped reasoningpart two"


class TestSessionFilenameSafety:
    def test_safe_session_filename_component_contains_traversal(self):
        # The sanitizer is the chokepoint: every session-ID-derived artifact
        # path goes through it, so it must always yield a single, traversal-free
        # path segment while leaving legitimate IDs untouched.
        from agent.session_persistence import _safe_session_filename_component as f
        for raw in ("../../etc/passwd", "/abs/path", "..\\win\\trav", "a/b/c"):
            out = f(raw)
            assert "/" not in out and "\\" not in out and ".." not in out, out
        # Legit IDs pass through unchanged; distinct IDs never collide.
        assert f("api-abc123def456") == "api-abc123def456"
        assert f("../a") != f("../b")


class TestGetMessagesUpToLastAssistant:
    def test_empty_list(self, agent):
        assert agent._get_messages_up_to_last_assistant([]) == []

    def test_no_assistant_returns_copy(self, agent):
        msgs = [{"role": "user", "content": "hi"}]
        result = agent._get_messages_up_to_last_assistant(msgs)
        assert result == msgs
        assert result is not msgs  # should be a copy


class TestMaskApiKey:
    def test_none_returns_none(self, agent):
        assert agent._mask_api_key_for_logs(None) is None


    def test_long_key_masked(self, agent):
        key = "sk-or-v1-abcdefghijklmnop"
        result = agent._mask_api_key_for_logs(key)
        assert result.startswith("sk-or-v1")
        assert result.endswith("mnop")
        assert "..." in result


# ===================================================================
# Group 2: State / Structure Methods
# ===================================================================


class TestInit:
    def test_anthropic_base_url_accepted(self):
        """Anthropic base URLs should route to native Anthropic client."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.anthropic_adapter._anthropic_sdk") as mock_anthropic,
        ):
            agent = AIAgent(
                api_key="test-key-1234567890",
                base_url="https://api.anthropic.com/v1/",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert agent.api_mode == "anthropic_messages"
            mock_anthropic.Anthropic.assert_called_once()

    def test_tool_delay_kwarg_is_deprecated_noop(self):
        """tool_delay stays accepted for compatibility but warns and is ignored."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
        ):
            with pytest.warns(DeprecationWarning, match="tool_delay"):
                AIAgent(
                    api_key="test-key-1234567890",
                    base_url="https://openrouter.ai/api/v1",
                    tool_delay=0,
                    quiet_mode=True,
                    skip_context_files=True,
                    skip_memory=True,
                )

    def test_prompt_caching_claude_openrouter(self):
        """Claude model via OpenRouter should enable prompt caching."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
        ):
            a = AIAgent(
                api_key="test-k...7890",
                model="anthropic/claude-sonnet-4-20250514",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert a._use_prompt_caching is True

    def test_prompt_caching_non_claude(self):
        """Non-Claude model should disable prompt caching."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
        ):
            a = AIAgent(
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                model="openai/gpt-4o",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert a._use_prompt_caching is False


    def test_prompt_caching_native_anthropic(self):
        """Native Anthropic provider should enable prompt caching."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.anthropic_adapter._anthropic_sdk"),
        ):
            a = AIAgent(
                api_key="test-key-1234567890",
                base_url="https://api.anthropic.com/v1/",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert a.api_mode == "anthropic_messages"
            assert a._use_prompt_caching is True

    def test_prompt_caching_cache_ttl_defaults_without_config(self):
        """cache_ttl falls back to the auto tier (never None) when prompt_caching is absent."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch("hermes_cli.config.load_config", return_value={}), patch("hermes_cli.config.load_config_readonly", return_value={}),
        ):
            a = AIAgent(
                api_key="test-k...7890",
                model="anthropic/claude-sonnet-4-20250514",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert a._cache_ttl is not None
            assert a._use_prompt_caching is True

    @pytest.mark.parametrize(
        "falsy_value", [False, None, "off", "false", "disabled", "no", "none"],
    )
    def test_prompt_caching_disabled_by_falsy_cache_ttl(self, falsy_value):
        """Falsy cache_ttl values should fully disable prompt caching."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"prompt_caching": {"cache_ttl": falsy_value}},
            ),
            patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"prompt_caching": {"cache_ttl": falsy_value}},
            ),
        ):
            a = AIAgent(
                api_key="test-k...7890",
                model="anthropic/claude-sonnet-4-20250514",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert a._use_prompt_caching is False
            assert a._use_native_cache_layout is False
            assert a._cache_ttl is None

    def test_prompt_caching_disable_survives_policy_rederivation(self):
        """The disable must survive anthropic_prompt_cache_policy() re-derivation
        (called during /model switch and fallback activation)."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"prompt_caching": {"cache_ttl": False}},
            ),
            patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"prompt_caching": {"cache_ttl": False}},
            ),
        ):
            a = AIAgent(
                api_key="test-k...7890",
                model="anthropic/claude-sonnet-4-20250514",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            assert a._cache_ttl is None
            # Re-run the policy (simulates /model switch or fallback)
            should_cache, use_native = a._anthropic_prompt_cache_policy()
            assert should_cache is False
            assert use_native is False
            assert a._use_prompt_caching is False


    def test_constructor_max_tokens_wins_over_config(self):
        """Explicit constructor max_tokens keeps programmatic callers stable."""
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"model": {"max_tokens": 4096}},
            ), patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"model": {"max_tokens": 4096}},
            ),
        ):
            a = AIAgent(
                api_key="test-k...7890",
                provider="custom",
                model="claude-opus-4-6-thinking",
                base_url="http://proxy.example/v1",
                max_tokens=8192,
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )

        assert a.max_tokens == 8192


class TestHydrateTodoStore:
    @staticmethod
    def _assistant_todo_call(call_id="c1", name="todo", arguments="{}"):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        }

    @pytest.mark.parametrize(
        "name,arguments",
        [
            ("todo_list", "{}"),
            ("tool_call", json.dumps({"calls": [{"name": "todo_list", "arguments": {}}]})),
        ],
        ids=["direct", "bridged"],
    )
    def test_todo_list_name_hydrates(self, agent, name, arguments):
        """Regression for #124960: the current name and its tool_call-bridged form pair like legacy ``todo``."""
        todos = [{"id": "t", "content": "Task", "status": "pending"}]
        history = [
            self._assistant_todo_call(name=name, arguments=arguments),
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"todos": todos, "revision": 3})},
        ]

        with patch("run_agent._set_interrupt"), patch("agent.interrupt_control._set_interrupt"):
            agent._hydrate_todo_store(history)

        assert agent._todo_store.snapshot() == {"todos": todos, "revision": 3}
        # The TUI resume path (no AIAgent yet) must pair the same call via the same predicate.
        assert tui_server._todo_state_from_history(history)["todos"] == todos

    def test_no_todo_in_history(self, agent):
        history = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        with patch("run_agent._set_interrupt"), patch("agent.interrupt_control._set_interrupt"):
            agent._hydrate_todo_store(history)
        assert not agent._todo_store.has_items()

    def test_newer_live_revision_wins_over_history(self, agent):
        agent._todo_store.restore(
            [{"id": "db", "content": "Current", "status": "in_progress"}],
            revision=5,
        )
        history = [
            self._assistant_todo_call(),
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": json.dumps(
                    {
                        "todos": [
                            {"id": "old", "content": "Old", "status": "pending"}
                        ],
                        "revision": 4,
                    }
                ),
            },
        ]

        with patch("run_agent._set_interrupt"), patch("agent.interrupt_control._set_interrupt"):
            agent._hydrate_todo_store(history)

        assert agent._todo_store.snapshot()["revision"] == 5
        assert agent._todo_store.read()[0]["id"] == "db"

    def test_history_recovers_newer_snapshot(self, agent):
        history = [
            self._assistant_todo_call(),
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": json.dumps(
                    {
                        "todos": [
                            {"id": "new", "content": "Recovered", "status": "pending"}
                        ],
                        "revision": 2,
                    }
                ),
            },
        ]

        with patch("run_agent._set_interrupt"), patch("agent.interrupt_control._set_interrupt"):
            agent._hydrate_todo_store(history)

        assert agent._todo_store.snapshot()["revision"] == 2
        assert agent._todo_store.read()[0]["id"] == "new"


class TestBuildSystemPrompt:
    def test_always_has_identity(self, agent):
        prompt = agent._build_system_prompt()
        assert DEFAULT_AGENT_IDENTITY in prompt

    def test_can_use_soul_identity_even_when_context_files_are_skipped(self):
        with (
            patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("terminal")),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch("agent.prompt_builder.load_soul_md", return_value="SOUL IDENTITY"),
        ):
            agent = AIAgent(
                api_key="test-k...7890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                load_soul_identity=True,
                skip_memory=True,
            )
            prompt = agent._build_system_prompt()

        assert "SOUL IDENTITY" in prompt
        assert DEFAULT_AGENT_IDENTITY not in prompt


    def test_memory_guidance_when_memory_tool_loaded(self, agent_with_memory_tool):
        agent_with_memory_tool._memory_enabled = True
        prompt = agent_with_memory_tool._build_system_prompt()
        from agent.prompt_builder import build_memory_guidance
        assert build_memory_guidance(True, True, skill_manage_available=False) in prompt

    def test_no_memory_guidance_when_both_builtin_stores_disabled(
        self, agent_with_memory_tool
    ):
        """Guidance must follow the stores, not just the tool's presence.

        With both built-in stores off, ``agent_init`` never builds a
        ``MemoryStore``, so every memory call returns "Memory is not
        available" — telling the model to save facts there is a dead
        instruction paid for on every API call.
        """
        from agent.prompt_builder import MEMORY_GUIDANCE, USER_PROFILE_GUIDANCE

        agent_with_memory_tool._memory_enabled = False
        agent_with_memory_tool._user_profile_enabled = False
        prompt = agent_with_memory_tool._build_system_prompt()
        assert MEMORY_GUIDANCE not in prompt
        assert USER_PROFILE_GUIDANCE not in prompt

    def test_profile_guidance_when_only_user_profile_enabled(
        self, agent_with_memory_tool
    ):
        """USER.md alone gets the narrower profile-only guidance.

        The full MEMORY_GUIDANCE block instructs the model to save notes to a
        MEMORY.md store that does not exist in this configuration, so the
        profile-specific block is injected instead.
        """
        from agent.prompt_builder import MEMORY_GUIDANCE

        agent_with_memory_tool._memory_enabled = False
        agent_with_memory_tool._user_profile_enabled = True
        prompt = agent_with_memory_tool._build_system_prompt()
        assert MEMORY_GUIDANCE not in prompt
        from agent.prompt_builder import build_memory_guidance
        assert build_memory_guidance(False, True, skill_manage_available=False) in prompt


    def test_datetime_is_date_only_not_minute_precision(self, agent):
        """Timestamp must be date-only (no HH:MM) so the system prompt
        stays byte-stable for the full day. Minute precision invalidates
        prefix-cache KV on every rebuild path (compression, fresh-agent
        gateway turns, session resume without a stored prompt).

        The trailing zone parenthetical -- e.g. ``(America/New_York, EDT,
        UTC-04:00)`` -- is exempt from the HH:MM check: a UTC offset is not
        time-of-day and is constant for the whole day (it shifts only at a DST
        transition), so it does not affect cache stability.
        """
        prompt = agent._build_system_prompt()
        # Find the line and strip it for inspection
        for line in prompt.splitlines():
            if line.startswith("Conversation started:"):
                # Must NOT contain AM/PM indicator (minute precision had %I:%M %p)
                assert " AM" not in line and " PM" not in line, (
                    f"Timestamp line has time-of-day, breaks daily cache stability: {line!r}"
                )
                # Must NOT contain a colon followed by two digits (HH:MM pattern)
                # in the date portion, i.e. everything before the zone suffix.
                import re as _re
                date_part = line.split(" (")[0]
                assert not _re.search(r":\d{2}", date_part), (
                    f"Timestamp line has HH:MM, breaks daily cache stability: {line!r}"
                )
                break
        else:
            assert False, "Expected a 'Conversation started:' line in the system prompt"

    def test_datetime_includes_utc_offset(self, agent):
        """Timestamp must carry an explicit UTC offset.

        Tools that accept instants (e.g. nutrition/calendar MCP servers) reject
        naive datetimes and require an offset. With a bare date the model has to
        infer EST vs EDT on its own, which is a coin-flip near a DST boundary and
        silently writes records onto the wrong day when it guesses wrong.
        """
        prompt = agent._build_system_prompt()
        import re as _re
        for line in prompt.splitlines():
            if line.startswith("Conversation started:"):
                assert _re.search(r"UTC[+-]\d{2}:\d{2}", line), (
                    f"Timestamp line is missing a UTC offset: {line!r}"
                )
                break
        else:
            assert False, "Expected a 'Conversation started:' line in the system prompt"

    def test_datetime_line_is_stable_across_rebuilds(self, agent):
        """Two rebuilds within the same day must produce a byte-identical
        timestamp line, or the prefix cache is invalidated on every rebuild."""
        def _line(p):
            return next(ln for ln in p.splitlines()
                        if ln.startswith("Conversation started:"))
        assert _line(agent._build_system_prompt()) == _line(agent._build_system_prompt())

    def test_skills_prompt_derives_available_toolsets_from_loaded_tools(self):
        tools = _make_tool_defs("web_search", "skills_list", "skill_view", "skill_manage")
        toolset_map = {
            "web_search": "web",
            "skills_list": "skills",
            "skill_view": "skills",
            "skill_manage": "skills",
        }

        with (
            patch("tools.schemas.get_tool_definitions", return_value=tools),
            patch(
                "tools.schemas.check_toolset_requirements",
                side_effect=AssertionError("should not re-check toolset requirements"),
            ),
            patch("tools.schemas.get_toolset_for_tool", create=True, side_effect=toolset_map.get),
            patch("agent.prompt_builder.build_skills_system_prompt", return_value="SKILLS_PROMPT") as mock_skills,
            patch("agent.process_bootstrap.OpenAI"),
        ):
            agent = AIAgent(
                api_key="test-k...7890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )

            prompt = agent._build_system_prompt()

        assert "SKILLS_PROMPT" in prompt
        assert mock_skills.call_args.kwargs["available_tools"] == set(toolset_map)
        assert mock_skills.call_args.kwargs["available_toolsets"] == {"web", "skills"}


class TestToolUseEnforcementConfig:
    """Tests for the agent.tool_use_enforcement config option."""


    def test_no_tools_never_injects(self):
        """Even with enforcement=true, no injection when agent has no tools."""
        from agent.prompt_builder import TOOL_USE_ENFORCEMENT_GUIDANCE
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"agent": {"tool_use_enforcement": True}},
            ), patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"agent": {"tool_use_enforcement": True}},
            ),
        ):
            a = AIAgent(
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
                enabled_toolsets=[],
            )
            a.client = MagicMock()
            prompt = a._build_system_prompt()
            assert TOOL_USE_ENFORCEMENT_GUIDANCE not in prompt


class TestExecutionGuidanceConfig:
    """End-to-end tests for the agent.execution_guidance config option —
    from config.yaml through agent_init to the built system prompt."""

    def _make_agent(self, model="deepseek/deepseek-v4-pro", execution_guidance=None):
        agent_cfg = {"tool_use_enforcement": False}
        if execution_guidance is not None:
            agent_cfg["execution_guidance"] = execution_guidance
        with (
            patch(
                "tools.schemas.get_tool_definitions",
                return_value=_make_tool_defs("terminal", "web_search"),
            ),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"agent": agent_cfg},
            ), patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"agent": agent_cfg},
            ),
        ):
            a = AIAgent(
                model=model,
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            a.client = MagicMock()
            return a


    def test_config_false_suppresses(self):
        from agent.prompt_builder import OPENAI_MODEL_EXECUTION_GUIDANCE
        agent = self._make_agent(
            model="deepseek/deepseek-v4-pro", execution_guidance=False
        )
        assert OPENAI_MODEL_EXECUTION_GUIDANCE not in agent._build_system_prompt()

    def test_config_list_matches(self):
        from agent.prompt_builder import OPENAI_MODEL_EXECUTION_GUIDANCE
        agent = self._make_agent(
            model="moonshotai/kimi-k3", execution_guidance=["kimi"]
        )
        assert OPENAI_MODEL_EXECUTION_GUIDANCE in agent._build_system_prompt()

    def test_config_list_non_match_suppresses(self):
        from agent.prompt_builder import OPENAI_MODEL_EXECUTION_GUIDANCE
        agent = self._make_agent(
            model="openai/gpt-4.1", execution_guidance=["kimi"]
        )
        assert OPENAI_MODEL_EXECUTION_GUIDANCE not in agent._build_system_prompt()


class TestTaskCompletionGuidance:
    """Tests for the universal task-completion / no-fabrication guidance
    (config.yaml ``agent.task_completion_guidance``).

    Unlike tool_use_enforcement, this block is model-family-agnostic — it
    targets cross-model failure modes (stopping after a stub; fabricating
    output when blocked) and should appear for every model by default."""

    def _make_agent(self, model="anthropic/claude-opus-4.8",
                    task_completion_guidance=True, **extra_cfg):
        agent_cfg = {"task_completion_guidance": task_completion_guidance}
        agent_cfg.update(extra_cfg)
        with (
            patch(
                "tools.schemas.get_tool_definitions",
                return_value=_make_tool_defs("terminal", "web_search"),
            ),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"agent": agent_cfg},
            ), patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"agent": agent_cfg},
            ),
        ):
            a = AIAgent(
                model=model,
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            a.client = MagicMock()
            return a

    def test_default_injects_for_claude(self):
        """The block must reach Claude by default — that's the
        primary motivating model family."""
        from agent.prompt_builder import TASK_COMPLETION_GUIDANCE
        agent = self._make_agent(model="anthropic/claude-opus-4.8")
        prompt = agent._build_system_prompt()
        assert TASK_COMPLETION_GUIDANCE in prompt


    def test_no_tools_no_injection(self):
        """Same gate as tool_use_enforcement — no tools means no guidance.
        The guidance refers to ``tool calls`` and ``tool output``; without
        tools it would be advice for a capability the agent doesn't have."""
        from agent.prompt_builder import TASK_COMPLETION_GUIDANCE
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"agent": {"task_completion_guidance": True}},
            ), patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"agent": {"task_completion_guidance": True}},
            ),
        ):
            a = AIAgent(
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
                enabled_toolsets=[],
            )
            a.client = MagicMock()
            assert TASK_COMPLETION_GUIDANCE not in a._build_system_prompt()


class TestEnvironmentProbeIntegration:
    """Tests for the local Python toolchain probe wiring (config.yaml
    ``agent.environment_probe``).  The probe itself is unit-tested in
    tests/agent/test_environment_probe.py; this class confirms it lands in the
    system prompt when enabled and stays out when disabled."""

    def _make_agent(self, model="anthropic/claude-opus-4.8",
                    environment_probe=True):
        with (
            patch(
                "tools.schemas.get_tool_definitions",
                return_value=_make_tool_defs("terminal"),
            ),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch(
                "hermes_cli.config.load_config",
                return_value={"agent": {"environment_probe": environment_probe}},
            ), patch(
                "hermes_cli.config.load_config_readonly",
                return_value={"agent": {"environment_probe": environment_probe}},
            ),
        ):
            a = AIAgent(
                model=model,
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            a.client = MagicMock()
            return a

    def test_probe_appears_when_problem_detected(self, monkeypatch):
        """When the probe finds something off, the line lands in the prompt."""
        from agent import environment_probe as env_probe
        env_probe._reset_cache_for_tests()
        monkeypatch.setattr(env_probe, "_python_version_of",
                            lambda b: {"python3": "3.11.15"}.get(b))
        monkeypatch.setattr(env_probe, "_has_pip_module", lambda b: False)
        monkeypatch.setattr(env_probe, "_detect_pep668", lambda b: True)
        monkeypatch.setattr(env_probe, "_pip_python_version", lambda: "3.12")
        monkeypatch.setattr(env_probe.shutil, "which",
                            lambda name: None if name == "uv" else "/usr/bin/" + name)

        agent = self._make_agent(environment_probe=True)
        prompt = agent._build_system_prompt()
        assert "Python toolchain:" in prompt
        assert "3.11.15" in prompt

    def test_probe_silent_on_clean_env(self, monkeypatch):
        """Clean environment → probe emits nothing → no line in prompt."""
        from agent import environment_probe as env_probe
        env_probe._reset_cache_for_tests()
        monkeypatch.setattr(env_probe, "_python_version_of",
                            lambda b: "3.13.3" if b == "python3" else None)
        monkeypatch.setattr(env_probe, "_has_pip_module", lambda b: True)
        monkeypatch.setattr(env_probe, "_detect_pep668", lambda b: False)
        monkeypatch.setattr(env_probe, "_pip_python_version", lambda: "3.13")
        monkeypatch.setattr(env_probe.shutil, "which", lambda name: None)

        agent = self._make_agent(environment_probe=True)
        prompt = agent._build_system_prompt()
        assert "Python toolchain:" not in prompt

    def test_probe_disabled_by_config(self, monkeypatch):
        """Even with detectable problems, the probe stays out when disabled."""
        from agent import environment_probe as env_probe
        env_probe._reset_cache_for_tests()
        monkeypatch.setattr(env_probe, "_python_version_of",
                            lambda b: {"python3": "3.11.15"}.get(b))
        monkeypatch.setattr(env_probe, "_has_pip_module", lambda b: False)
        monkeypatch.setattr(env_probe, "_detect_pep668", lambda b: True)
        monkeypatch.setattr(env_probe, "_pip_python_version", lambda: "3.12")
        monkeypatch.setattr(env_probe.shutil, "which", lambda name: None)

        agent = self._make_agent(environment_probe=False)
        prompt = agent._build_system_prompt()
        assert "Python toolchain:" not in prompt


class TestAttributionConfigIntegration:
    """``agent.attribution`` from load_config_readonly through init into the prompt.

    Factory tests construct ``_attribution`` directly and would stay green if
    the config key were wrong. This patches the loader ``init_agent`` reads.
    """

    def _make_agent(self, attribution=None):
        agent_section = {}
        if attribution is not None:
            agent_section["attribution"] = attribution
        cfg = {"agent": agent_section}
        with (
            patch(
                "model_tools.get_tool_definitions",
                return_value=_make_tool_defs("terminal"),
            ),
            patch("model_tools.check_toolset_requirements", return_value={}),
            patch("agent.process_bootstrap.OpenAI"),
            patch("hermes_cli.config.load_config", return_value=cfg),
            patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        ):
            agent = AIAgent(
                model="anthropic/claude-opus-4.8",
                api_key="test-key-1234567890",
                base_url="https://openrouter.ai/api/v1",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
            agent.client = MagicMock()
            return agent

    def test_default_when_key_absent(self):
        prompt = self._make_agent(attribution=None)._build_system_prompt()
        assert "built by Nous Research" in prompt
        assert "(by Nous Research)" in prompt

    def test_custom_attribution_rebrands_prompt(self):
        prompt = self._make_agent(attribution="Acme Corp")._build_system_prompt()
        assert "built by Acme Corp." in prompt
        assert "(by Acme Corp)" in prompt
        assert "Nous Research" not in prompt

    def test_empty_attribution_drops_clause_keeps_help_pointer(self):
        prompt = self._make_agent(attribution="")._build_system_prompt()
        assert "built by" not in prompt
        assert "(by" not in prompt
        assert "hermes-agent.nousresearch.com/docs" in prompt

    def test_non_string_attribution_falls_back_to_default(self):
        prompt = self._make_agent(attribution=123)._build_system_prompt()
        assert "built by Nous Research" in prompt


class TestInvalidateSystemPrompt:
    def test_clears_cache(self, agent):
        agent._cached_system_prompt = "cached value"
        agent._invalidate_system_prompt()
        assert agent._cached_system_prompt is None


class TestBuildApiKwargs:
    def test_basic_kwargs(self, agent):
        messages = [{"role": "user", "content": "hi"}]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs["model"] == agent.model
        assert kwargs["messages"] is messages

    def test_explicit_request_local_tools_reach_native_transport(self, agent, monkeypatch):
        from agent.prompt_caching import build_prompt_cache_plan

        canonical_tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        plan = build_prompt_cache_plan(
            [{"role": "system", "content": "stable\nvolatile"}, {"role": "user", "content": "lookup"}],
            canonical_tools,
            native_anthropic=True,
            static_system_prefix="stable",
            direct_native_tool_cache=True,
        )
        transport = MagicMock()
        transport.build_kwargs.side_effect = lambda **kwargs: kwargs
        agent.api_mode = "anthropic_messages"
        agent.provider = "anthropic"
        agent.base_url = "https://api.anthropic.com"
        monkeypatch.setattr(agent, "_get_transport", lambda: transport)
        monkeypatch.setattr(agent, "_prepare_anthropic_messages_for_api", lambda messages: messages)

        kwargs = agent._build_api_kwargs(plan.messages, tools_for_api=plan.tools)

        assert "cache_control" not in canonical_tools[-1]
        assert kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral"}

    def test_public_moonshot_kimi_k2_5_omits_temperature(self, agent):
        """Kimi models should NOT have client-side temperature overrides.

        The Kimi gateway selects the correct temperature server-side.
        """
        agent.base_url = "https://api.moonshot.ai/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.model = "kimi-k2.5"
        messages = [{"role": "user", "content": "hi"}]

        kwargs = agent._build_api_kwargs(messages)

        assert "temperature" not in kwargs


    def test_kimi_coding_endpoint_disables_thinking(self, agent):
        """When reasoning_config.enabled=False, thinking should be disabled
        and reasoning_effort should be omitted entirely — mirroring Kimi
        CLI's with_thinking("off") which maps to reasoning_effort=None."""
        agent.provider = "kimi-coding"
        agent.base_url = "https://api.kimi.com/coding/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.model = "kimi-for-coding"
        agent.reasoning_config = {"enabled": False}
        messages = [{"role": "user", "content": "hi"}]

        kwargs = agent._build_api_kwargs(messages)

        assert kwargs["extra_body"]["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in kwargs


    def test_provider_preferences_injected(self, agent):
        agent.provider = "openrouter"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.providers_allowed = ["Anthropic"]
        messages = [{"role": "user", "content": "hi"}]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs["extra_body"]["provider"]["only"] == ["Anthropic"]


    def test_reasoning_config_default_openrouter(self, agent):
        """Default reasoning config for OpenRouter should be medium."""
        agent.provider = "openrouter"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.model = "anthropic/claude-sonnet-4-20250514"
        messages = [{"role": "user", "content": "hi"}]
        kwargs = agent._build_api_kwargs(messages)
        reasoning = kwargs["extra_body"]["reasoning"]
        assert reasoning["enabled"] is True


    def test_reasoning_not_sent_for_unsupported_openrouter_model(self, agent):
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.model = "minimax/minimax-m2.5"
        messages = [{"role": "user", "content": "hi"}]
        kwargs = agent._build_api_kwargs(messages)
        assert "reasoning" not in kwargs.get("extra_body", {})


    def test_qwen_portal_formats_messages_and_metadata(self, agent):
        agent.provider = "qwen-oauth"
        agent.base_url = "https://portal.qwen.ai/v1"
        agent._base_url_lower = agent.base_url.lower()
        agent.session_id = "sess-123"
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "assistant", "content": "Got it"},
            {"role": "user", "content": "hi"},
        ]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs["metadata"]["sessionId"] == "sess-123"
        assert kwargs["extra_body"]["vl_high_resolution_images"] is True
        assert isinstance(kwargs["messages"][0]["content"], list)
        assert kwargs["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert kwargs["messages"][2]["content"][0]["text"] == "hi"

    def test_qwen_portal_normalizes_bare_string_content_parts(self, agent):
        agent.provider = "qwen-oauth"
        agent.base_url = "https://portal.qwen.ai/v1"
        agent._base_url_lower = agent.base_url.lower()
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "system"}]},
            {"role": "user", "content": ["hello", {"type": "text", "text": "world"}]},
        ]
        kwargs = agent._build_api_kwargs(messages)
        user_content = kwargs["messages"][1]["content"]
        assert user_content[0] == {"type": "text", "text": "hello"}
        assert user_content[1] == {"type": "text", "text": "world"}


    def test_non_custom_provider_unaffected(self, agent):
        """OpenRouter provider with effort=none should NOT inject think=false."""
        agent.provider = "openrouter"
        agent.model = "qwen/qwen3.5-plus-02-15"
        agent.reasoning_config = {"effort": "none"}
        messages = [{"role": "user", "content": "hi"}]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs.get("extra_body", {}).get("think") is None


class TestBuildAssistantMessage:
    @staticmethod
    def _enable_native_compaction(agent):
        agent.api_mode = "codex_responses"
        agent.provider = "openai-codex"
        agent.model = "gpt-5.6-sol"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        agent._base_url_hostname = "chatgpt.com"
        agent._base_url_lower = agent.base_url
        agent.codex_responses_native_compaction = True
        agent.compression_enabled = True
        agent.runtime_capabilities = {"native_compaction": True}

    def test_basic_message(self, agent):
        msg = _mock_assistant_msg(content="Hello!")
        result = agent._build_assistant_message(msg, "stop")
        assert result["role"] == "assistant"
        assert result["content"] == "Hello!"
        assert result["finish_reason"] == "stop"

    def test_native_checkpoint_arms_real_usage_preflight_deferral(self, agent):
        checkpoint = {
            "type": "compaction",
            "encrypted_content": "opaque-checkpoint",
            "_issuer_kind": "codex_backend",
        }
        msg = _mock_assistant_msg(content="Compacted")
        msg.codex_reasoning_items = [checkpoint]
        agent.context_compressor.note_native_compaction_checkpoint = MagicMock()
        self._enable_native_compaction(agent)

        from agent.usage_anchor import capture_usage_anchor, set_usage_anchor

        history = [{"role": "user", "content": "before compaction"}]
        set_usage_anchor(agent, capture_usage_anchor(255_000, 100, history), turn_base=True)
        result = agent._build_assistant_message(msg, "stop")

        assert result["codex_reasoning_items"] == [checkpoint]
        agent.context_compressor.note_native_compaction_checkpoint.assert_called_once_with()
        assert agent._usage_anchor is None
        assert agent._turn_base_usage_anchor is None

    def test_native_checkpoint_remains_compatible_with_plugin_context_engine(self, agent):
        checkpoint = {
            "type": "compaction",
            "encrypted_content": "opaque-checkpoint",
            "_issuer_kind": "codex_backend",
        }
        msg = _mock_assistant_msg(content="Compacted")
        msg.codex_reasoning_items = [checkpoint]
        agent.context_compressor = SimpleNamespace(threshold_tokens=204_000)
        self._enable_native_compaction(agent)

        result = agent._build_assistant_message(msg, "stop")

        assert result["codex_reasoning_items"] == [checkpoint]

    @pytest.mark.parametrize("encrypted_content", ["", " "])
    def test_malformed_checkpoint_does_not_arm_deferral(
        self, agent, encrypted_content
    ):
        note_checkpoint = MagicMock()
        agent.context_compressor.note_native_compaction_checkpoint = note_checkpoint
        malformed = {
            "type": "compaction",
            "encrypted_content": encrypted_content,
        }
        msg = _mock_assistant_msg(content="Compacted")
        msg.codex_reasoning_items = [malformed]
        self._enable_native_compaction(agent)

        result = agent._build_assistant_message(msg, "stop")

        assert result["codex_reasoning_items"] == [malformed]
        note_checkpoint.assert_not_called()

    def test_ineligible_route_checkpoint_does_not_arm_deferral(self, agent):
        note_checkpoint = MagicMock()
        agent.context_compressor.note_native_compaction_checkpoint = note_checkpoint
        checkpoint = {"type": "compaction", "encrypted_content": "opaque-checkpoint"}
        msg = _mock_assistant_msg(content="Compacted")
        msg.codex_reasoning_items = [checkpoint]

        result = agent._build_assistant_message(msg, "stop")

        assert result["codex_reasoning_items"] == [checkpoint]
        note_checkpoint.assert_not_called()


    def test_tool_call_extra_content_preserved(self, agent):
        """Gemini thinking models attach extra_content with thought_signature
        to tool calls. This must be preserved so subsequent API calls include it."""
        tc = _mock_tool_call(
            name="get_weather", arguments='{"city":"NYC"}', call_id="c2"
        )
        tc.extra_content = {"google": {"thought_signature": "abc123"}}
        msg = _mock_assistant_msg(content="", tool_calls=[tc])
        result = agent._build_assistant_message(msg, "tool_calls")
        assert result["tool_calls"][0]["extra_content"] == {
            "google": {"thought_signature": "abc123"}
        }


class TestFormatToolsForSystemMessage:
    def test_no_tools_returns_empty_array(self, agent):
        agent.tools = []
        assert agent._format_tools_for_system_message() == "[]"


    def test_formats_multiple_tools(self, agent):
        agent.tools = _make_tool_defs("web_search", "terminal", "read_file")
        result = agent._format_tools_for_system_message()
        parsed = json.loads(result)
        assert len(parsed) == 3
        names = {t["name"] for t in parsed}
        assert names == {"web_search", "terminal", "read_file"}
