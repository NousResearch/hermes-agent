"""``pre_compression`` sees the full transcript before it is summarized."""

from unittest.mock import patch

import pytest

from agent.conversation_compression import compress_context
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.agent.test_compaction_events import _Agent, _compressor, _messages


@pytest.fixture
def ctx(monkeypatch):
    mgr = PluginManager()
    mgr._discovered = True
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    return PluginContext(PluginManifest(name="compaction-steer", source="user"), mgr)


def test_pre_compression_sees_the_transcript_and_cannot_change_it(ctx):
    """The hook fires once with the whole transcript, and mutating it does not corrupt what is summarized."""
    seen, summarized = [], []

    def hook(messages, **kw):
        seen.append(([m["content"] for m in messages], kw["session_id"], kw["platform"], kw["compression_count"]))
        messages.clear()

    ctx.register_hook("pre_compression", hook)
    agent = _Agent(_compressor(abort_on_summary_failure=True))
    original = _messages()

    def summarize(turns, **_kw):
        summarized.extend(turns)
        return "SANITIZED SUMMARY"

    with patch.object(agent.context_compressor, "_generate_summary", side_effect=summarize):
        compressed, _ = compress_context(agent, _messages(), "system prompt", approx_tokens=80_000, trigger="pre_api")

    assert seen == [([m["content"] for m in original], "session-events-test", "cli", 0)]
    assert summarized and len(compressed) < len(original)
