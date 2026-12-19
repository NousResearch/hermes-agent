"""``pre_compression`` sees the transcript before it is summarized, and what a hook returns reaches the
summarizer as material to keep (ported from QwenLM/qwen-code#18656, building on #93391)."""

from unittest.mock import patch

import pytest

from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.agent.test_compaction_events import _Agent, _compressor, _messages
from agent.conversation_compression import compress_context


@pytest.fixture
def ctx(monkeypatch):
    mgr = PluginManager()
    mgr._discovered = True
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    return PluginContext(PluginManifest(name="compaction-steer", source="user"), mgr)


def test_hook_context_reaches_the_summarizer_and_cannot_touch_the_transcript(ctx):
    seen, summarizer_context = [], []

    def steer(messages, **kw):
        seen.append((len(messages), kw["session_id"], kw["in_place"]))
        messages.clear()  # a snapshot: the live transcript must not change
        return {"context": "Keep ticket TICKET-42 and the failing test name."}

    def boom(**_kw):
        raise RuntimeError("plugin bug")

    ctx.register_hook("pre_compression", steer)
    ctx.register_hook("pre_compression", boom)
    ctx.register_hook("pre_compression", lambda **_kw: "  ")  # blank returns add nothing
    agent = _Agent(_compressor(abort_on_summary_failure=True))
    original = _messages()

    def summarize(turns, memory_context="", **_kw):
        summarizer_context.append(memory_context)
        return "SANITIZED SUMMARY"

    with patch.object(agent.context_compressor, "_generate_summary", side_effect=summarize):
        compressed, _ = compress_context(agent, _messages(), "system prompt", approx_tokens=80_000, trigger="pre_api")

    assert seen == [(len(original), "session-events-test", False)]
    assert summarizer_context == ["Keep ticket TICKET-42 and the failing test name."]
    assert len(compressed) < len(original)


def test_no_listener_leaves_memory_context_untouched():
    from agent.context_engine import fire_pre_compression

    assert fire_pre_compression("provider says hi", [{"role": "user", "content": "x"}], None, in_place=False) == "provider says hi"
