"""Production-shape coverage for reasoning_echo: the real init read.

Salvaged from #73811 per the consolidation triage on #76503 and adapted to this
PR's per-active-provider `model.reasoning_echo` design.

Other reasoning_echo tests hand-set `agent._reasoning_echo_flag`. These drive
`AIAgent._read_reasoning_echo_from_config`, the reader `init_agent` uses, which answers
False on any error, so a broken read would otherwise kill the feature silently.

The agent is a named custom provider (`providers.<name>` resolves at runtime to
`provider == "custom"`): the flag must take effect there too, not key on the name.

Uses a temp HERMES_HOME + real `load_config_readonly` (the config cache is
path-keyed, so this is hermetic) — no live server, no hand-set flag.
"""

from __future__ import annotations

from agent.agent_runtime_helpers import copy_reasoning_content_for_api
from run_agent import AIAgent


def _write_home(tmp_path, monkeypatch, reasoning_echo: bool):
    """Point HERMES_HOME at a temp profile declaring a named custom provider."""
    home = tmp_path / "hermes"
    home.mkdir()
    lines = [
        "model:",
        "  default: kimi-k3",
        "  provider: llamacpp-k3",
    ]
    if reasoning_echo:
        lines.append("  reasoning_echo: true")
    lines += [
        "providers:",
        "  llamacpp-k3:",
        "    base_url: http://127.0.0.1:8098/v1",
        "    key_env: LLAMACPP_KEY",
    ]
    (home / "config.yaml").write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Drop any path-keyed config cache from a prior test.
    try:
        from hermes_cli import config as _cfg
        for name in ("_CONFIG_CACHE", "_config_cache"):
            if hasattr(_cfg, name):
                getattr(_cfg, name).clear()
    except Exception:
        pass


def _agent_with_init_flag() -> AIAgent:
    """Build an agent and materialize the echo flag with init_agent's own config reader."""
    agent = object.__new__(AIAgent)
    agent._reasoning_echo_flag = agent._read_reasoning_echo_from_config()
    agent.provider = "custom"          # what the resolver returns for a named custom provider
    agent.base_url = "http://127.0.0.1:8098/v1"
    agent.model = "kimi-k3"
    agent.verbose_logging = False
    return agent


class TestReasoningEchoResolverE2E:

    def test_flag_materializes_from_real_config_and_echoes(self, tmp_path, monkeypatch):
        """reasoning_echo: true -> flag True via the real init read -> reasoning kept."""
        _write_home(tmp_path, monkeypatch, reasoning_echo=True)
        agent = _agent_with_init_flag()
        assert agent._reasoning_echo_flag is True
        assert agent._reasoning_echo_opt_in() is True
        assert agent._needs_thinking_reasoning_pad() is True

        source = {"role": "assistant", "content": "calling a tool",
                  "reasoning_content": "the model's chain of thought"}
        api_msg = dict(source)
        copy_reasoning_content_for_api(agent, source, api_msg)
        assert api_msg["reasoning_content"] == "the model's chain of thought"

    def test_flag_absent_still_replays_but_never_pads(self, tmp_path, monkeypatch):
        """No reasoning_echo -> flag False: real reasoning is still replayed (replay is the
        default on every route that can read it), but a reasoning-less turn is not padded."""
        _write_home(tmp_path, monkeypatch, reasoning_echo=False)
        agent = _agent_with_init_flag()
        assert agent._reasoning_echo_flag is False
        assert agent._reasoning_echo_opt_in() is False

        source = {"role": "assistant", "content": "calling a tool",
                  "reasoning_content": "the model's chain of thought"}
        api_msg = dict(source)
        copy_reasoning_content_for_api(agent, source, api_msg)
        assert api_msg["reasoning_content"] == "the model's chain of thought"

        bare = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}
        api_bare = dict(bare)
        copy_reasoning_content_for_api(agent, bare, api_bare)
        assert "reasoning_content" not in api_bare
