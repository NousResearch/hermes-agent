"""Zero-mock properties for the detached compaction agents gateway hygiene and ``/compress`` build.

Real ``AIAgent`` objects routed to a loopback ``FakeLLMServer``, a real ``GatewayRunner`` in a fresh
profile home per example, and a user context-engine plugin in ``$HERMES_HOME/plugins`` loaded by the
real plugin discovery.

Properties:

* ``_seed_hygiene_system_prompt`` + ``_rebuild_system_prompt_at_boundary``: a seeded agent keeps the stored
  prompt object at the commit boundary (or an empty one when the row has none) and never builds a new
  prompt; an unseeded (live) agent always rebuilds from its own builder;
* ``_hmwa_hygiene_build_agent`` / ``_build_manual_compression_agent``: the context engine starts once with
  the conversation's real platform (``cli`` when none), then the agent is stamped as the hygiene surface
  and its auto prompt-cache tier re-resolved (``5m``);
* the cold ``/compress`` estimate (``_request_tokens``) prices a legacy name-list tools pin like the
  restored resident agent, and a modern pin like the resident too.

Stand-ins: ``FakeLLMServer`` (network boundary); the context-engine plugin (third-party engine that
records ``on_session_start``); the live agent's cached prompt is a state seed (what an earlier turn
cached).
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.compaction.conversation_compression import _rebuild_system_prompt_at_boundary
from gateway.run import _GATEWAY_HYGIENE_PLATFORM, _seed_hygiene_system_prompt
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import close_stores_under
from tests.fakes.fake_llm_provider import FakeLLMServer

_SLOW = settings(deadline=None, phases=[Phase.explicit, Phase.reuse, Phase.generate],
                 suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_STORED = "You are Hermes.\n\n## Skills (mandatory)\n<available_skills>\n- a: b\n</available_skills>"

_ENGINE = '''
import json, os
from agent.context_engine import ContextEngine


class CacheTtlEngine(ContextEngine):
    name = "cache-ttl-test"

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None):
        return messages

    def on_session_start(self, session_id, **kwargs):
        with open(os.path.join(os.environ["HERMES_HOME"], "engine_starts.jsonl"), "a") as log:
            log.write(json.dumps(kwargs.get("platform")) + "\\n")


def register(ctx):
    ctx.register_context_engine(CacheTtlEngine())
'''


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


@contextlib.contextmanager
def _home(**config):
    with tempfile.TemporaryDirectory(prefix="r4w2-hyg-") as tmp:
        home = Path(tmp)
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        token = set_hermes_home_override(home)
        saved = {key: os.environ.get(key) for key in ("HERMES_HOME", "HERMES_SESSION_SOURCE",
                                                       "HERMES_SESSION_SOURCE_EXPLICIT", "HERMES_SINGLE_QUERY_SESSION")}
        os.environ["HERMES_HOME"] = tmp
        for key in list(saved)[1:]:
            os.environ.pop(key, None)
        try:
            yield home
        finally:
            for key, old in saved.items():
                os.environ.pop(key, None) if old is None else os.environ.__setitem__(key, old)
            close_stores_under(home)
            reset_hermes_home_override(token)
            gc.collect()


def _agent(llm, toolsets=("memory",)):
    from run_agent import AIAgent
    return AIAgent(base_url=llm.base_url, api_key="sk-fake", provider="custom", model="fake-model", quiet_mode=True,
                   skip_context_files=True, skip_memory=True, enabled_toolsets=list(toolsets), session_id="sess-1")


_prompt = st.one_of(st.none(), st.just(""), st.just("   \n"), st.just(_STORED),
                    st.text(alphabet="abc XYZ#\n", min_size=1, max_size=40).filter(str.strip))


@settings(_SLOW, max_examples=2)
@given(stored=_prompt, seeded=st.booleans(), with_row=st.booleans())
@example(stored=_STORED, seeded=True, with_row=True)
@example(stored=None, seeded=True, with_row=False)
@example(stored=_STORED, seeded=False, with_row=True)
def test_seeded_compaction_agent_keeps_the_stored_prompt_and_a_live_agent_rebuilds(llm, stored, seeded, with_row):
    """At the commit boundary a seeded hygiene / ``/compress`` agent returns exactly the prompt it was seeded
    with (the stored row's, else empty) and builds nothing; a live agent rebuilds from its builder."""
    with _home():
        agent = _agent(llm)
        try:
            fresh = agent._build_system_prompt("")
            if seeded:
                row = {"system_prompt": stored} if with_row else None
                has_prompt = bool(with_row and isinstance(stored, str) and stored.strip())
                assert _seed_hygiene_system_prompt(agent, row) is has_prompt
                result = _rebuild_system_prompt_at_boundary(agent, "")
                assert result is agent._cached_system_prompt
                if has_prompt:
                    assert result is stored
                else:
                    assert result == ""  # a build would have produced the agent's full prompt
            else:
                agent._cached_system_prompt = stored if stored is not None else _STORED  # an earlier turn's cache
                result = _rebuild_system_prompt_at_boundary(agent, "")
                assert result == fresh == agent._cached_system_prompt and result != _STORED
        finally:
            agent.close()


@settings(_SLOW, max_examples=1)
@given(kind=st.sampled_from(["hygiene", "manual"]), platform=st.sampled_from([None, "telegram", "discord"]))
@example(kind="hygiene", platform=None)
@example(kind="manual", platform="telegram")
def test_compaction_agents_start_the_engine_on_the_real_platform_then_stamp_hygiene(llm, kind, platform):
    """Both detached compaction-agent builders start the configured context engine once with the
    conversation's platform, then stamp the agent as the hygiene surface on the ``5m`` auto tier."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    with _home(context={"engine": "cache-ttl-test"}) as home:
        plugin = home / "plugins" / "cache-ttl-test"
        plugin.mkdir(parents=True)
        (plugin / "__init__.py").write_text(_ENGINE, encoding="utf-8")
        runner = GatewayRunner(GatewayConfig())
        runtime = dict(api_key="fixture-key", provider="custom", base_url=llm.base_url)
        if platform:
            runtime["platform"] = platform

        async def build():
            if kind == "hygiene":
                entry = runner.session_store.get_or_create_session(
                    SessionSource(platform=Platform.TELEGRAM, chat_id="77", user_id="u", chat_type="dm"))
                agent, _ = await runner._hmwa_hygiene_build_agent("fixture-model", runtime, entry)
                return agent
            return await runner._build_manual_compression_agent("manual-cache", "fixture-model", runtime)

        agent = asyncio.run(build())
        try:
            starts = [json.loads(line) for line in (home / "engine_starts.jsonl").read_text().splitlines()]
            assert starts == [platform or "cli"]
            assert agent.platform == _GATEWAY_HYGIENE_PLATFORM
            assert agent._cache_ttl == "5m"
        finally:
            agent.close()
            runner.session_store.close_all_db_handles()
            runner.close_all_session_db_handles()


@settings(_SLOW, max_examples=2)
@given(names=st.lists(st.sampled_from(["pin_probe_a", "pin_probe_b", "pin_probe_c"]), min_size=1, max_size=3,
                      unique=True), size=st.integers(20, 300), prompt=st.integers(0, 80))
@example(names=["pin_probe_a"], size=250, prompt=40)
def test_cold_estimate_prices_a_legacy_name_list_pin_like_the_restored_agent(llm, names, size, prompt):
    """A legacy tools pin (a bare name list) restores each tool's current definition, so the cold ``/compress``
    estimate prices those definitions like the resident agent restored from the same pin; a modern pin too."""
    from agent.tool_snapshot import restore_agent_tool_prefix
    from gateway.session_mutation_compress import _request_tokens
    from tools.registry import registry
    schemas = {name: {"name": name, "description": f"Read {name}. " * size, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}} for name in names}
    for name, schema in schemas.items():
        registry.register(name=name, toolset="pin-probe", schema=schema, handler=lambda a, **k: "{}")
    text = "Assistant instructions. " * prompt
    try:
        with _home(tools={"tool_search": {"enabled": "off"}}):  # the pinned tools stay in tools[] as-is
            resident = _agent(llm, toolsets=("pin-probe",))
            try:
                _seed_hygiene_system_prompt(resident, {"system_prompt": text})
                restore_agent_tool_prefix(resident, list(names))
                messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
                warm = _request_tokens(resident, messages)
                tools = [{"type": "function", "function": dict(schemas[name])} for name in names]
                cold = _request_tokens(None, messages, {"system_prompt": text, "tool_names": json.dumps(list(names))})
                modern = _request_tokens(None, messages, {"system_prompt": text, "tool_names": json.dumps({"tools": tools})})
                bare = _request_tokens(None, messages, {"system_prompt": text, "tool_names": None})
                assert (cold, modern) == (warm, warm) and warm > bare, (cold, modern, warm, bare)
            finally:
                resident.close()
    finally:
        for name in names:
            registry.deregister(name)


@pytest.mark.xfail(strict=True, reason="production: a legacy name-list pin is priced from the raw registry schema, "
                   "while the restored agent sends the normalized one (``required: []`` added)")
def test_cold_estimate_of_a_legacy_pin_matches_the_normalized_schema_the_agent_sends(llm):
    from agent.tool_snapshot import restore_agent_tool_prefix
    from gateway.session_mutation_compress import _request_tokens
    from tools.registry import registry
    schema = {"name": "pin_probe_norm", "description": "Read a document. " * 40,
              "parameters": {"type": "object", "properties": {}}}
    registry.register(name="pin_probe_norm", toolset="pin-probe-norm", schema=schema, handler=lambda a, **k: "{}")
    try:
        with _home(tools={"tool_search": {"enabled": "off"}}):
            resident = _agent(llm, toolsets=("pin-probe-norm",))
            try:
                restore_agent_tool_prefix(resident, ["pin_probe_norm"])
                messages = [{"role": "user", "content": "hi"}]
                cold = _request_tokens(None, messages, {"system_prompt": "", "tool_names": json.dumps(["pin_probe_norm"])})
                _seed_hygiene_system_prompt(resident, None)
                assert cold == _request_tokens(resident, messages)
            finally:
                resident.close()
    finally:
        registry.deregister("pin_probe_norm")
