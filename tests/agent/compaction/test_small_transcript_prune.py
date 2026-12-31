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
