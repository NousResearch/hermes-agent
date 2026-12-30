"""A successful compaction hands allocator pages back to the OS.

The compressed-away message dicts are the largest allocation a long session
ever frees, but Python's arena allocator keeps those pages in the process heap
— RSS retains the pre-compaction high-water mark until exit. #76905's
trim_memory lifecycle covers the gateway/TUI housekeeping loops but not the
CLI compression path, so compress() now calls
``trim_memory(reason="post-compression", collect=False)`` after a successful
pass (a full GC freezes every thread, #146375).

Stand-ins: ``trim_memory`` is the allocator boundary (glibc ``malloc_trim``,
a no-op elsewhere), so it is replaced by a recording function; RSS is not
observable here. ``_generate_summary`` stands in for the summary LLM call.
"""
from hermes_cli import mem_trim
from agent.compaction.context_compressor import ContextCompressor


def _compressor(threshold_tokens: int = 24_576) -> ContextCompressor:
    cc = ContextCompressor(
        model="test-model",
        threshold_percent=0.75,
        protect_first_n=5,
        protect_last_n=20,
        quiet_mode=True,
        config_context_length=40960,
        provider="test",
    )
    cc.threshold_tokens = threshold_tokens  # pin; don't couple to window math
    cc._generate_summary = lambda *a, **k: "Summary of earlier turns."
    return cc


def _messages(n: int, size: int = 1500) -> list:
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role, "content": f"m{i} " + "z" * size})
    return msgs


def test_successful_compression_trims_once_and_survives_a_trim_failure(monkeypatch):
    calls = []

    def failing_trim(*a, **kw):
        calls.append((a, kw))
        raise RuntimeError("allocator says no")

    monkeypatch.setattr(mem_trim, "trim_memory", failing_trim)

    cc = _compressor()
    out = cc.compress(_messages(14), current_tokens=100_000)

    assert calls == [((), {"reason": "post-compression", "collect": False})]
    assert cc._last_compression_made_progress is True
    assert isinstance(out, list) and out, "compress() must still return messages"
