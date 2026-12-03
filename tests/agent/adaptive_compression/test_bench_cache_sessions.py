"""Pure parts of the cache/session benchmark: SSE folding and the per-request summary."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[3] / "evals" / "adaptive_compression" / "bench_cache_sessions.py"
_spec = importlib.util.spec_from_file_location("bench_cache_sessions", _PATH)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def _sse(obj):
    return b"data: " + json.dumps(obj).encode() + b"\n"


def test_parse_stream_and_summary_use_uncached_prefill():
    clock = iter([5.0]).__next__
    lines = [_sse({"choices": [{"delta": {"reasoning": "hm"}}]}), _sse({"choices": [{"delta": {"content": "Hi"}}]}),
             _sse({"choices": [], "usage": {"prompt_tokens": 110_056, "prompt_tokens_details": {"cached_tokens": 102_400}},
                   "timings": {"prompt_n": 110_056, "prompt_ms": 14_044, "predicted_n": 64, "predicted_ms": 2_353}}),
             b"data: [DONE]\n"]
    result = bench.parse_stream(lines, 1.0, clock=clock)
    assert result["text"] == "Hi" and result["ttft_s"] == 4.0
    row = bench.summarize("grow", "grow-1", result, 16.5)
    assert row["uncached_tokens"] == 7_656 and row["uncached_prefill_tps"] == 545.1
    assert row["reported_prefill_tps"] == 7836.5 and row["cache_hit_ratio"] == 0.93
    assert row["decode_tps"] == 27.2
