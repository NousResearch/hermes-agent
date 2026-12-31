"""A short transcript can exceed the budget before there is a window to summarize."""

from pathlib import Path

import pytest

from agent.compaction.context_compressor import ContextCompressor
from tools import results


def _compressor(protect_first_n=2, protect_last_n=2):
    return ContextCompressor(
        model="test/model", threshold_percent=0.85, protect_first_n=protect_first_n,
        protect_last_n=protect_last_n, quiet_mode=True, config_context_length=100_000,
    )


def _read(call_id, body):
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}},
        ]},
        {"role": "tool", "tool_call_id": call_id, "content": body},
    ]


def _short_chat():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "compare the files"},
        *_read("first", "a" * 58_000),
        *_read("second", "b" * 58_000),
        {"role": "assistant", "content": "done"},
    ]


def test_short_chat_archives_old_result_then_backs_off_without_a_strike(hermes_home):
    compressor = _compressor()
    messages = _short_chat()
    pruned = compressor.compress(messages, current_tokens=90_000)

    assert pruned[:3] == messages[:3] and pruned[4:] == messages[4:]
    stub = pruned[3]["content"]
    assert len(stub) < 1000 and results.has_archive_pointer(stub)
    archive = Path(hermes_home) / "cache/pruned" / Path(stub.split(results.ARCHIVE_POINTER_SEP)[1]).name
    assert archive.read_bytes() == messages[3]["content"].encode()
    assert compressor._last_compression_made_progress
    assert compressor._ineffective_compression_count == 0

    assert compressor.compress(pruned, current_tokens=90_000) is pruned
    assert not compressor._last_compression_made_progress
    assert compressor._compression_block_reason().startswith("structural_backoff:")
    assert compressor._ineffective_compression_count == 0


@pytest.mark.parametrize("protected", ["head", "pending", "signed"])
def test_short_chat_preserves_results_that_need_verbatim_replay(protected, hermes_home):
    messages = _short_chat()
    compressor = _compressor(protect_first_n=3 if protected == "head" else 2,
                             protect_last_n=4 if protected == "pending" else 2)
    if protected == "pending":
        # The whole chat is in the tail, so pressure would excerpt this oversized unread result.
        messages = messages[:4]
        messages[-1]["content"] = "unread result " * 30_000
    elif protected == "signed":
        messages[-1]["codex_reasoning_items"] = [{"type": "reasoning", "encrypted_content": "signed"}]

    assert compressor.compress(messages, current_tokens=90_000) is messages
    assert not compressor._last_compression_made_progress
    assert not list((Path(hermes_home) / "cache/pruned").glob("*"))


@pytest.mark.parametrize("failure", ["unavailable", "pointer_larger_than_savings"])
def test_short_chat_requires_recoverable_net_savings(monkeypatch, hermes_home, failure):
    compressor = _compressor()
    messages = _short_chat()
    if failure == "unavailable":
        monkeypatch.setattr(results, "_archive_backend", lambda: None)
    else:
        # Dedup alone would shrink this result, but the published path costs more than it saves.
        messages[3]["content"] = messages[5]["content"] = "same " * 45
        monkeypatch.setattr(results, "_archive_stub_path", lambda path: "/mounted/" + "x" * 240)
        monkeypatch.setattr(results, "_archive_backend", lambda: "docker")

    assert compressor.compress(messages, current_tokens=90_000) is messages
    assert not compressor._last_compression_made_progress
    assert not list((Path(hermes_home) / "cache/pruned").glob("*"))


@pytest.fixture
def agent(hermes_home):
    from run_agent import AIAgent

    host = AIAgent(
        model="test/model", provider="custom", api_key="offline", base_url="http://127.0.0.1:9/v1",
        quiet_mode=True, skip_memory=True, skip_context_files=True, enabled_toolsets=[],
    )
    host._compression_feasibility_checked = True
    return host


def test_todo_refresh_preserves_protected_head_when_it_erases_prune_savings(agent):
    agent.context_compressor = _compressor(protect_first_n=3, protect_last_n=4)
    head = "head " * 70_000
    duplicate = "same " * 60
    reads = [_read(str(i), body) for i, body in enumerate((head, duplicate, duplicate))]
    messages = [
        {"role": "user", "content": "compare"},
        {"role": "assistant", "content": "", "tool_calls": [call["tool_calls"][0] for call, _ in reads]},
        *(result for _, result in reads),
        {"role": "assistant", "content": "done"},
    ]
    # The duplicate saves less than the injected snapshot costs.
    agent._todo_store.write([
        {"id": str(i), "content": "Verify file contents and report any discrepancies before shipping."}
        for i in range(4)
    ])

    committed, _ = agent._compress_context(messages, "sys", approx_tokens=90_000)

    assert committed[2]["content"] == head
    assert results.has_archive_pointer(committed[3]["content"])
    assert committed[4]["content"] == duplicate


def test_short_prune_commit_preserves_summarizer_backoff(agent):
    compressor = agent.context_compressor = _compressor()
    compressor.record_completed_compaction(used_fallback=True)
    compressor.record_completed_compaction(used_fallback=True)
    assert compressor._fallback_compression_streak == 2
    assert compressor._fallback_streak_skip({})
    deadline = compressor._fallback_probe_at

    committed, _ = agent._compress_context(_short_chat(), "sys", approx_tokens=90_000)

    assert results.has_archive_pointer(committed[3]["content"])
    assert compressor._fallback_compression_streak == 2
    assert compressor._fallback_probe_at == deadline
