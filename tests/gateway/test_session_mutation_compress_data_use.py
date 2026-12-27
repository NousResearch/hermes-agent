"""A cold /compress must protect the previous handoff even after it leaves the summary window."""
import asyncio
from contextlib import closing, nullcontext
from types import SimpleNamespace

from agent import context_compressor
from agent.message_metadata import data_use_requirement, stamp_data_use
from gateway import session_policy
from gateway.session_mutation_compress import prepare_compress
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.connectors.data_use import session_data_use


def test_cold_compress_protects_replayed_summary(monkeypatch):
    history = [{"role": role, "content": f"turn {i} " + "detail " * 80}
               for i in range(10) for role in ("user", "assistant")]
    history[2] = {
        "role": "user", "_compressed_summary": True,
        "content": f"{context_compressor.SUMMARY_PREFIX}\nprior fact\n{context_compressor._SUMMARY_END_MARKER}",
    }
    stamp_data_use(history[2], ["zero_retention"])
    requests = []

    def summarize(*, messages, data_use, **kwargs):
        # A standalone handoff re-enters via the prompt, not the rows selected for summarization.
        requests.append((messages, session_data_use() | data_use | data_use_requirement(messages)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Updated checkpoint"))])

    monkeypatch.setattr(context_compressor, "call_llm", summarize)
    monkeypatch.setattr(context_compressor, "get_model_context_length", lambda *a, **kw: 100_000)
    config = {"compression": {"protect_first_n": 2, "protect_last_n": 2}}
    policy = SimpleNamespace(safe_mode=True, ignore_user_config=True, config=lambda authority: config)
    monkeypatch.setattr(session_policy, "restore_policy", lambda receipt: policy)
    monkeypatch.setattr(session_policy, "policy_scope", lambda policy, authority: nullcontext())
    runner = SimpleNamespace(_resolve_session_agent_runtime=lambda **kw: ("test/model", {}))
    live = SimpleNamespace(source=SimpleNamespace(platform="cli"), route="agent:main:cli")
    snapshot = {"receipt": {"policy": {}}, "target": "s1"}
    with closing(open_persistence(profile_scope(), eager=True)) as store:
        seed_session(store, "s1", "cli")
        seed_messages(store, "s1", *history)
        authority = SimpleNamespace(runner=runner, persistence=store, profile_id=str(store.scope.profile_dir))
        asyncio.run(prepare_compress(authority, live, {}, {"snapshot": snapshot}))

    [(messages, requirements)] = requests
    assert any("prior fact" in m["content"] for m in messages)
    assert requirements == {"zero_retention"}
