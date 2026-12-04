"""Tests for MiniMax provider hardening — context lengths, thinking, catalog, beta headers, transport."""

from unittest.mock import patch




class TestMinimaxM3StaleCacheGuard:
    """Pre-catalog builds resolved M3 via the generic 'minimax' catch-all
    (204,800) and persisted it before the 'minimax-m3' (1M) catalog entry
    existed.  The step-1 cache guard must drop that stale value and re-resolve
    to 1M, while leaving correct M2.x entries (204,800) untouched.
    """




    def test_m2_cache_not_clobbered(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        import importlib
        import agent.model_metadata as mm
        importlib.reload(mm)
        base = "https://api.minimaxi.com/anthropic"
        # 204,800 is the CORRECT value for M2.x — guard must not touch it.
        for slug in ("MiniMax-M2.7", "MiniMax-M2.5", "MiniMax-M2.1"):
            mm.save_context_length(slug, base, 204_800)
            ctx = mm.get_model_context_length(
                slug, base_url=base, api_key="", provider="minimax-cn"
            )
            assert ctx == 204_800, f"{slug} should stay 204800, got {ctx}"



class TestMinimaxThinkingSupport:
    """Verify that MiniMax gets manual thinking (not adaptive).

    MiniMax's Anthropic-compat endpoint officially supports the thinking
    parameter (https://platform.minimax.io/docs/api-reference/text-anthropic-api).
    It should get manual thinking (type=enabled + budget_tokens), NOT adaptive
    thinking (which is Claude 4.6-only).
    """

    def test_minimax_m27_gets_manual_thinking(self):
        from agent.anthropic_adapter import build_anthropic_kwargs
        kwargs = build_anthropic_kwargs(
            model="MiniMax-M2.7",
            messages=[{"role": "user", "content": "hello"}],
            tools=None,
            max_tokens=4096,
            reasoning_config={"enabled": True, "effort": "medium"},
        )
        assert "thinking" in kwargs
        assert kwargs["thinking"]["type"] == "enabled"
        assert "budget_tokens" in kwargs["thinking"]
        # MiniMax should NOT get adaptive thinking or output_config
        assert "output_config" not in kwargs


class TestMinimaxM4AdaptiveThinking:
    """MiniMax-M4 / M3.1-Flash implement the ADAPTIVE thinking contract.

    The M4 generation on MiniMax's Anthropic-compatible endpoint takes
    ``thinking.type=adaptive`` plus ``output_config.effort``
    (low|medium|high|xhigh|max, default max).  It REJECTS
    ``thinking.type=disabled`` and ``effort: none`` with HTTP 400
    ("requires adaptive thinking"), and it IGNORES the legacy ``budget_tokens``
    control — only ``output_config.effort`` actually moves the depth.

    Routing these models down Hermes' legacy manual-thinking path therefore
    silently disabled the user's ``reasoning_effort`` knob: every turn ran at
    the server's own default (max).  These tests pin the adaptive route.

    Live-verified against https://api.minimax.cn/anthropic (2026-12-04):
    effort=low -> ~103-147 thinking tokens vs effort=max -> ~238-260.
    """

    ADAPTIVE_MODELS = ("MiniMax-M4", "MiniMax-M3.1-Flash")

    def test_m4_generation_is_minimax_adaptive_family(self):
        from agent.anthropic_endpoints import _model_name_is_minimax_family
        for m in self.ADAPTIVE_MODELS:
            assert _model_name_is_minimax_family(m) is True, m
        # vendor-prefixed form
        assert _model_name_is_minimax_family("minimax/minimax-m4") is True

    def test_legacy_minimax_models_are_not_adaptive_family(self):
        """M3 and older default to thinking OFF and only opt in to adaptive,
        so they must NOT be swept into the adaptive route."""
        from agent.anthropic_endpoints import _model_name_is_minimax_family
        for m in ("MiniMax-M3", "MiniMax-M2.7", "MiniMax-M2.5", "MiniMax-M2.1", "MiniMax-M2"):
            assert _model_name_is_minimax_family(m) is False, m

    def test_m4_generation_supports_adaptive_thinking(self):
        from agent.anthropic_adapter import _supports_adaptive_thinking
        for m in self.ADAPTIVE_MODELS:
            assert _supports_adaptive_thinking(m) is True, m

    def test_m4_gets_adaptive_thinking_and_effort(self):
        from agent.anthropic_adapter import build_anthropic_kwargs
        kwargs = build_anthropic_kwargs(
            model="MiniMax-M4",
            messages=[{"role": "user", "content": "hello"}],
            tools=None,
            max_tokens=4096,
            reasoning_config={"enabled": True, "effort": "low"},
        )
        assert kwargs["thinking"]["type"] == "adaptive"
        assert kwargs["output_config"]["effort"] == "low"
        # budget_tokens is the legacy knob M4 ignores — it must not be sent.
        assert "budget_tokens" not in kwargs["thinking"]

    def test_m4_effort_level_reaches_the_wire(self):
        """Each Hermes effort level must surface as the matching MiniMax
        ``output_config.effort`` value (the knob Hermes used to lose)."""
        from agent.anthropic_adapter import build_anthropic_kwargs
        for hermes_effort, minimax_effort in (
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "max"),
        ):
            kwargs = build_anthropic_kwargs(
                model="MiniMax-M4",
                messages=[{"role": "user", "content": "hello"}],
                tools=None,
                max_tokens=4096,
                reasoning_config={"enabled": True, "effort": hermes_effort},
            )
            assert kwargs["output_config"]["effort"] == minimax_effort, hermes_effort

    def test_m3_1_flash_also_gets_adaptive(self):
        from agent.anthropic_adapter import build_anthropic_kwargs
        kwargs = build_anthropic_kwargs(
            model="MiniMax-M3.1-Flash",
            messages=[{"role": "user", "content": "hello"}],
            tools=None,
            max_tokens=4096,
            reasoning_config={"enabled": True, "effort": "low"},
        )
        assert kwargs["thinking"]["type"] == "adaptive"
        assert kwargs["output_config"]["effort"] == "low"

    def test_disabled_reasoning_omits_thinking_entirely(self):
        """M4 400s on ``thinking.type=disabled`` ("requires adaptive thinking"),
        so a disabled reasoning config must send NO thinking parameter at all
        rather than an explicit disable."""
        from agent.anthropic_adapter import build_anthropic_kwargs
        kwargs = build_anthropic_kwargs(
            model="MiniMax-M4",
            messages=[{"role": "user", "content": "hello"}],
            tools=None,
            max_tokens=4096,
            reasoning_config={"enabled": False},
        )
        assert "thinking" not in kwargs
        assert "output_config" not in kwargs

    def test_other_vendors_are_unaffected(self):
        """The adaptive gate must not widen to models outside the MiniMax M4/M3.1
        generation (they keep the legacy manual path)."""
        from agent.anthropic_adapter import _supports_adaptive_thinking
        for m in ("minimax-m2", "qwen3-max", "glm-4.6", "gpt-5.4"):
            assert _supports_adaptive_thinking(m) is False, m

    def test_claude_and_kimi_routes_are_unchanged(self):
        from agent.anthropic_adapter import _supports_adaptive_thinking
        assert _supports_adaptive_thinking("claude-opus-5") is True
        assert _supports_adaptive_thinking("k3") is True






class TestMinimaxBetaHeaders:
    """MiniMax Anthropic-compat endpoints reject fine-grained-tool-streaming beta.

    Verify that build_anthropic_client omits the tool-streaming beta for MiniMax
    (both global and China domains) while keeping it for native Anthropic and
    other third-party endpoints.  Covers the fix for #6510 / #6555.
    """

    _TOOL_BETA = "fine-grained-tool-streaming-2025-05-14"
    _THINKING_BETA = "interleaved-thinking-2025-05-14"

    # -- helper ----------------------------------------------------------

    def _build_and_get_betas(self, api_key, base_url=None):
        """Build client, return the anthropic-beta header string."""
        from agent.anthropic_adapter import build_anthropic_client
        with patch("agent.anthropic_adapter._anthropic_sdk") as mock_sdk:
            build_anthropic_client(api_key, base_url=base_url)
            kwargs = mock_sdk.Anthropic.call_args[1]
            headers = kwargs.get("default_headers", {})
            return headers.get("anthropic-beta", "")

    # -- MiniMax global --------------------------------------------------

    def test_minimax_global_omits_tool_streaming(self):
        betas = self._build_and_get_betas(
            "mm-key-123", base_url="https://api.minimax.io/anthropic"
        )
        assert self._TOOL_BETA not in betas
        assert self._THINKING_BETA in betas


    # -- MiniMax China ---------------------------------------------------



    # -- Non-MiniMax keeps full betas ------------------------------------




    # -- _common_betas_for_base_url unit tests ---------------------------







class TestMinimaxApiMode:
    """Verify determine_api_mode returns anthropic_messages for MiniMax providers.

    The MiniMax /anthropic endpoint speaks Anthropic Messages wire format,
    not OpenAI chat completions.  The overlay transport must reflect this
    so that code paths calling determine_api_mode() without a base_url
    (e.g. /model switch) get the correct api_mode.
    """

    def test_minimax_returns_anthropic_messages(self):
        from hermes_cli.providers import determine_api_mode
        assert determine_api_mode("minimax") == "anthropic_messages"








class TestMinimaxPreserveDots:
    """Verify that MiniMax model names preserve dots through the Anthropic adapter.

    MiniMax model IDs like 'MiniMax-M2.7' must NOT have dots converted to
    hyphens — the endpoint expects the exact name with dots.
    """

    def test_minimax_provider_preserves_dots(self):
        from types import SimpleNamespace
        agent = SimpleNamespace(provider="minimax", base_url="")
        from run_agent import AIAgent
        assert AIAgent._anthropic_preserve_dots(agent) is True









    def test_normalize_preserves_m25_free_dot(self):
        from agent.anthropic_message_convert import normalize_model_name
        assert normalize_model_name("minimax-m2.5-free", preserve_dots=True) == "minimax-m2.5-free"





class TestMinimaxSwitchModelCredentialGuard:
    """Verify switch_model() does not leak Anthropic credentials to MiniMax.

    The __init__ path correctly guards against this (line 761), but switch_model()
    must mirror that guard. Without it, /model switch to minimax with no explicit
    api_key would fall back to resolve_anthropic_token() and send Anthropic creds
    to the MiniMax endpoint.
    """

    def test_switch_to_minimax_does_not_resolve_anthropic_token(self):
        """switch_model() should NOT call resolve_anthropic_token() for MiniMax."""
        from unittest.mock import patch, MagicMock

        with patch("run_agent.AIAgent.__init__", return_value=None):
            from run_agent import AIAgent
            agent = AIAgent.__new__(AIAgent)
            agent.provider = "anthropic"
            agent.model = "claude-sonnet-4"
            agent.api_key = "sk-ant-fake"
            agent.base_url = "https://api.anthropic.com"
            agent.api_mode = "anthropic_messages"
            agent._anthropic_base_url = "https://api.anthropic.com"
            agent._anthropic_api_key = "sk-ant-fake"
            agent._is_anthropic_oauth = False
            agent._client_kwargs = {}
            agent.client = None
            agent._anthropic_client = MagicMock()
            agent._fallback_chain = []

        with patch("agent.anthropic_adapter.build_anthropic_client") as mock_build, \
             patch("agent.anthropic_credentials.resolve_anthropic_token", return_value="sk-ant-leaked") as mock_resolve, \
             patch("agent.anthropic_credentials._is_oauth_token", return_value=False):

            agent.switch_model(
                new_model="MiniMax-M2.7",
                new_provider="minimax",
                api_mode="anthropic_messages",
                api_key="mm-key-123",
                base_url="https://api.minimax.io/anthropic",
            )
            # resolve_anthropic_token should NOT be called for non-Anthropic providers
            mock_resolve.assert_not_called()
            # The key passed to build_anthropic_client should be the MiniMax key
            build_args = mock_build.call_args
            assert build_args[0][0] == "mm-key-123"
