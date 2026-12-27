"""The gateway's own ``/compress`` fires ``pre_compression`` too, except for a session that opted out of the profile."""
import asyncio
from contextlib import closing, nullcontext
from types import SimpleNamespace

import pytest

from agent import context_compressor
from gateway import session_policy
from gateway.session_mutation_compress import prepare_compress
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.parametrize("bypass", [False, True])
def test_gateway_compress_fires_pre_compression_unless_the_session_bypasses_the_profile(monkeypatch, bypass):
    seen, prompts = [], []

    def hook(messages, **kw):
        seen.append((len(messages), kw["session_id"], kw["platform"], kw["compression_count"]))
        return {"context": "Keep ticket TICKET-42"}

    mgr = PluginManager()
    mgr._discovered = True
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    PluginContext(PluginManifest(name="steer", source="user"), mgr).register_hook("pre_compression", hook)

    def summarize(*, messages, **_kw):
        prompts.append(str(messages))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Updated checkpoint"))])

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    monkeypatch.setattr(context_compressor, "get_model_context_length", lambda *a, **kw: 100_000)
    config = {"compression": {"protect_first_n": 2, "protect_last_n": 2}}
    # --ignore-user-config alone; --safe-mode implies it.
    policy = SimpleNamespace(
        safe_mode=False, ignore_user_config=bypass, platform="desktop", config=lambda authority: config)
    monkeypatch.setattr(session_policy, "restore_policy", lambda receipt: policy)
    monkeypatch.setattr(session_policy, "policy_scope", lambda policy, authority: nullcontext())
    runner = SimpleNamespace(_resolve_session_agent_runtime=lambda **kw: ("test/model", {}))
    # No resident agent: an earlier /compress evicted it, so the count is the live session's.
    live = SimpleNamespace(source=SimpleNamespace(platform="local"), route="agent:main:local", compression_count=2)
    history = [{"role": role, "content": f"turn {i} " + "detail " * 80}
               for i in range(10) for role in ("user", "assistant")]
    with closing(open_persistence(profile_scope(), eager=True)) as store:
        seed_session(store, "s1", "cli")
        seed_messages(store, "s1", *history)
        authority = SimpleNamespace(runner=runner, persistence=store, profile_id=str(store.scope.profile_dir))
        snapshot = {"receipt": {"policy": {}}, "target": "s1"}
        asyncio.run(prepare_compress(authority, live, {}, {"snapshot": snapshot}))

    [prompt] = prompts
    assert ("TICKET-42" in prompt) is not bypass
    # The platform is the policy's: the one the session's other hooks report.
    assert seen == ([] if bypass else [(20, "s1", "desktop", 2)])
