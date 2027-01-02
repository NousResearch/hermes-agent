"""A ``transform_tool_result`` hook that stamps the wall clock runs once, when the tool result is new.

Every later request resends that stamped result byte for byte: the next turn on the same agent, and a
fresh agent restored from ``state.db``. So the provider prefix cache keeps hitting after the hook.
Only a real compaction rewrites the prefix, and the cache clock names it ``compacted``. Checked on
each wire that renders tool results (Chat Completions, Responses, Anthropic Messages) by digesting
the final request kwargs the provider would receive. Nothing leaves the process.
"""

import copy
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.plugins as plugins_mod
import hermes_yaml as yaml
from agent.prompt_cache_lifecycle.divergence import diverged_at, request_pieces
from run_agent import AIAgent

_STAMP = "[hook stamped "
_PLUGIN = (
    "import time\n"
    "def _stamp(result=None, **kw):\n"
    "    return f'{result}\\n[hook stamped {time.time_ns()}]'\n"
    "def register(ctx):\n"
    "    ctx.register_hook('transform_tool_result', _stamp)\n"
)
# api_mode -> (provider, base_url, model, kind of the piece a rewritten tool result lands in)
_WIRES = {
    "chat_completions": ("openrouter", "https://openrouter.ai/api/v1", "test/model", "tool"),
    "codex_responses": ("openai-codex", "https://chatgpt.com/backend-api/codex", "gpt-5-codex", "tool"),
    # Anthropic carries tool_result blocks inside a user message.
    "anthropic_messages": ("anthropic", "https://api.anthropic.com", "claude-sonnet-4-6", "user"),
}


def _block(**fields):
    return SimpleNamespace(model_dump=lambda **_: dict(fields), **fields)


def _usage(api_mode: str):
    """A warm cache read, so the prompt-cache clock has a window to invalidate."""
    if api_mode == "codex_responses":
        return SimpleNamespace(input_tokens=100, output_tokens=1, total_tokens=101,
                               input_tokens_details=SimpleNamespace(cached_tokens=60))
    if api_mode == "anthropic_messages":
        return SimpleNamespace(input_tokens=40, output_tokens=1, cache_read_input_tokens=60,
                               cache_creation_input_tokens=0)
    return SimpleNamespace(prompt_tokens=100, completion_tokens=1, total_tokens=101,
                           prompt_tokens_details=SimpleNamespace(cached_tokens=60))


def _tool_call_response(api_mode: str, path: str):
    args = {"path": path}
    if api_mode == "codex_responses":
        return SimpleNamespace(
            output=[SimpleNamespace(type="function_call", id="fc_1", call_id="call_1", name="read_file",
                                    arguments=json.dumps(args))],
            usage=_usage(api_mode),
            status="completed", model="gpt-5-codex")
    if api_mode == "anthropic_messages":
        return SimpleNamespace(
            stop_reason="tool_use", model="claude-sonnet-4-6",
            content=[_block(type="tool_use", id="toolu_1", name="read_file", input=args)],
            usage=_usage(api_mode))
    call = SimpleNamespace(id="call_1", type="function",
                           function=SimpleNamespace(name="read_file", arguments=json.dumps(args)))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call]),
                                 finish_reason="tool_calls")],
        model="test/model", usage=_usage(api_mode))


def _text_response(api_mode: str, text: str):
    if api_mode == "codex_responses":
        return SimpleNamespace(
            output=[SimpleNamespace(type="message",
                                    content=[SimpleNamespace(type="output_text", text=text)])],
            usage=_usage(api_mode),
            status="completed", model="gpt-5-codex")
    if api_mode == "anthropic_messages":
        return SimpleNamespace(
            stop_reason="end_turn", model="claude-sonnet-4-6",
            content=[_block(type="text", text=text)],
            usage=_usage(api_mode))
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None),
                                 finish_reason="stop")],
        model="test/model", usage=_usage(api_mode))


@pytest.fixture()
def stamping_plugin():
    """A real user plugin, loaded through plugin discovery, stamping every tool result."""
    home = Path(os.environ["HERMES_HOME"])
    plugin_dir = home / "plugins" / "tsstamp"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: tsstamp\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    # Title generation off: it is an auxiliary request this test has no provider for.
    config = {"plugins": {"enabled": ["tsstamp"]}, "auxiliary": {"title_generation": {"enabled": False}},
              "compression": {"protect_first_n": 1, "protect_last_n": 2, "tail_mode": "legacy"}}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    plugins_mod._plugin_manager = plugins_mod.PluginManager()
    plugins_mod.discover_plugins()
    assert plugins_mod.has_hook("transform_tool_result")
    yield
    plugins_mod._plugin_manager = plugins_mod.PluginManager()


@pytest.fixture()
def store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=tmp_path))
    yield db
    db.close()


def _resumed(store) -> list[dict]:
    """The model history a resumed session replays, read back from the store."""
    return [m.as_openai_message() for m in store.messages.read_resume_conversations("s1").model]


class _Wire:
    """Scripted provider behind the real request build: records each request's final kwargs."""

    def __init__(self, api_mode: str, path: str):
        self.api_mode, self.path, self.requests = api_mode, path, []

    def __call__(self, api_kwargs):
        self.requests.append(copy.deepcopy(api_kwargs))
        if len(self.requests) == 1:
            return _tool_call_response(self.api_mode, self.path)
        return _text_response(self.api_mode, f"answer {len(self.requests)}")


def _agent(monkeypatch, api_mode: str, db, wire: _Wire) -> AIAgent:
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", lambda **kw: SimpleNamespace(
        api_key=kw.get("api_key"), base_url=kw.get("base_url"), close=lambda: None))
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *a, **kw: {})
    provider, base_url, model, _kind = _WIRES[api_mode]
    agent = AIAgent(api_key="test-key-1234567890", provider=provider, base_url=base_url, model=model,
                    api_mode=api_mode, persistence=db, session_id="s1", enabled_toolsets=["file"],
                    platform="cli", quiet_mode=True, max_iterations=4, skip_context_files=True,
                    skip_memory=True)
    agent._disable_streaming = True
    agent.compression_enabled = False
    monkeypatch.setattr(agent, "_interruptible_api_call", wire)
    return agent


def _tool_texts(request: dict) -> list[str]:
    """Every tool-result body the request carries, whatever the wire spells it as."""
    found = []
    for item in request.get("messages") or request.get("input") or []:
        if item.get("role") == "tool" or item.get("type") == "function_call_output":
            found.append(json.dumps(item.get("content", item.get("output"))))
        if isinstance(item.get("content"), list):  # Anthropic tool_result blocks ride a user message
            found += [json.dumps(b.get("content")) for b in item["content"]
                      if isinstance(b, dict) and b.get("type") == "tool_result"]
    return found


def _divergence(requests: list[dict]) -> list[str]:
    pieces = [request_pieces(r) for r in requests]
    return [diverged_at(prev, cur) for prev, cur in itertools.pairwise(pieces)]


@pytest.mark.parametrize("api_mode", list(_WIRES))
def test_stamped_tool_result_is_resent_unchanged_across_turns_and_restore(
        monkeypatch, tmp_path, stamping_plugin, store, api_mode):
    notes = tmp_path / "notes.txt"
    notes.write_text("alpha\nbeta\n", encoding="utf-8")
    wire = _Wire(api_mode, str(notes))

    first = _agent(monkeypatch, api_mode, store, wire)
    turn1 = first.run_conversation("please read notes.txt")
    first.run_conversation("thanks, summarize", conversation_history=turn1["messages"])
    second = _agent(monkeypatch, api_mode, store, wire)
    second.run_conversation("one more", conversation_history=_resumed(store))

    # Tool round, its answer, next turn, restored turn: each extends the previous request exactly.
    assert len(wire.requests) == 4
    assert _divergence(wire.requests) == ["none", "none", "none"]
    stamped = {text for request in wire.requests for text in _tool_texts(request)}
    assert len(stamped) == 1, stamped
    assert _STAMP in next(iter(stamped)) and "alpha" in next(iter(stamped))

    # Control: the digest is not blind to the hook. A replay that re-ran it would be named.
    rerun = copy.deepcopy(wire.requests[-1])
    for item in rerun.get("messages") or rerun.get("input"):
        if item.get("role") == "tool":
            item["content"] = item["content"].replace(_STAMP, _STAMP + "1")
        elif item.get("type") == "function_call_output":
            item["output"] = item["output"].replace(_STAMP, _STAMP + "1")
        elif isinstance(item.get("content"), list):
            for b in item["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    b["content"] = json.loads(json.dumps(b["content"]).replace(_STAMP, _STAMP + "1"))
    assert diverged_at(request_pieces(wire.requests[-2]), request_pieces(rerun)) == _WIRES[api_mode][3]


@pytest.mark.parametrize("api_mode", list(_WIRES))
def test_a_real_compaction_is_the_one_labelled_prefix_rewrite(
        monkeypatch, tmp_path, stamping_plugin, store, api_mode):
    from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
    from agent.compaction.modes.manual import compress_now, parse_compress_args
    from agent.prompt_cache_clock import cache_window

    notes = tmp_path / "notes.txt"
    notes.write_text("alpha\nbeta\n", encoding="utf-8")
    wire = _Wire(api_mode, str(notes))
    agent = _agent(monkeypatch, api_mode, store, wire)
    result = agent.run_conversation("please read notes.txt")
    for i in range(4):
        result = agent.run_conversation(f"filler turn {i} " + "lorem ipsum " * 400,
                                        conversation_history=result["messages"])
    assert set(_divergence(wire.requests)) == {"none"}
    assert getattr(cache_window(agent), "reason", None) not in {None, "compacted"}

    summary = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content="## Goal\nRead notes.\n## Progress\nNotes read."))])
    agent.compression_enabled = True
    monkeypatch.setattr("agent.compaction.context_compressor.call_llm", lambda **_kw: summary)
    compacted = compress_now(agent, result["messages"], parse_compress_args("here 1"))
    finalize_context_engine_compression_notification(agent, committed=True)
    assert compacted.status == "compressed"
    assert len(compacted.after_messages) < len(result["messages"])
    # The cache clock labels the boundary before the next request goes out.
    assert getattr(cache_window(agent), "reason", None) == "compacted"

    after = agent.run_conversation("after compaction", conversation_history=compacted.after_messages)
    agent.run_conversation("and again", conversation_history=after["messages"])
    # The compaction rewrites the prefix exactly once; the compacted history is the new stable prefix.
    rewrite, next_turn = _divergence(wire.requests)[-2:]
    assert rewrite not in {"none", "unknown"} and next_turn == "none"
