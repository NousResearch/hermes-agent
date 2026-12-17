"""A ``pre_compression`` hook may defer an elective (threshold) compaction once per turn; a hard overflow
always compacts, whatever the hook says. The transcript is never rewritten by a deferred pass."""

from unittest.mock import patch

import pytest

from agent.conversation_compression import compress_context, compression_blocked_transiently
from agent.shell_hooks import _parse_response
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.agent.test_compaction_events import _Agent, _compressor, _messages


@pytest.fixture
def ctx(monkeypatch):
    mgr = PluginManager()
    mgr._discovered = True
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    return PluginContext(PluginManifest(name="compaction-defer", source="user"), mgr)


def _plugin_defer(**_kw):
    return {"defer": True, "reason": "still extracting the failing test id"}


def _shell_defer(**_kw):  # the decision-block shell dialect, parsed exactly as a shell hook's stdout is
    return _parse_response("pre_compression", '{"decision": "block", "reason": "still extracting"}')


@pytest.mark.parametrize("defer_hook", [_plugin_defer, _shell_defer], ids=["plugin", "shell"])
def test_elective_compaction_defers_once_per_turn_and_keeps_the_transcript(ctx, defer_hook):
    seen, extracted, summaries = [], [], []

    def hook(messages, **kw):
        seen.append((kw["trigger"], kw["deferrable"]))
        extracted.extend(m["content"].split()[2] for m in messages if m["role"] == "user")
        return defer_hook()

    ctx.register_hook("pre_compression", hook)
    agent = _Agent(_compressor(abort_on_summary_failure=True))
    agent._current_turn_id = "turn-1"
    live = _messages()
    with patch.object(agent.context_compressor, "_generate_summary", side_effect=lambda *a, **k: summaries.append(1) or "S"):
        first, _ = compress_context(agent, live, "system prompt", approx_tokens=80_000, trigger="pre_api")
        assert first is live and len(live) == len(_messages()) and summaries == []
        assert compression_blocked_transiently(agent)  # turn loops treat it as a defer, not "incompressible"
        second, _ = compress_context(agent, live, "system prompt", approx_tokens=80_000, trigger="post_tool")
        agent._current_turn_id = "turn-2"
        third, _ = compress_context(agent, second, "system prompt", approx_tokens=80_000, trigger="pre_api")

    assert seen == [("pre_api", True), ("post_tool", False), ("pre_api", True)]
    assert "0" in extracted  # the hook read the transcript before any summary replaced it
    assert len(second) < len(live) and summaries == [1]  # the second attempt that turn compacted
    assert third is second  # a new turn may defer once again


@pytest.mark.parametrize("trigger,kwargs", [
    ("overflow", {"bypass_cooldown": True}),
    ("manual", {"force": True}),
    ("pre_api", {}),  # an elective trigger whose request already exceeds the model window
])
def test_overflow_manual_and_window_busting_compaction_ignore_a_defer(ctx, trigger, kwargs):
    seen = []
    ctx.register_hook("pre_compression", lambda **kw: seen.append(kw["deferrable"]) or _plugin_defer())
    agent = _Agent(_compressor(abort_on_summary_failure=True))
    tokens = 120_000 if trigger == "pre_api" else 80_000
    with patch.object(agent.context_compressor, "_generate_summary", return_value="SUMMARY"):
        compressed, _ = compress_context(agent, _messages(), "system prompt", approx_tokens=tokens, trigger=trigger, **kwargs)
    assert seen == [False] and len(compressed) < len(_messages())
