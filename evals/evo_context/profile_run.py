"""Profile ContextCompressor.compress / prune on a synthetic transcript with a stubbed summarizer (no network)."""
from __future__ import annotations
import copy, cProfile, pstats, sys, time, os
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(__file__))
from gen import transcript
from agent.context_compressor import ContextCompressor

def make(ctx=200_000):
    c = ContextCompressor(model="test/model", quiet_mode=True, config_context_length=ctx)
    c._call_summary_llm = lambda *a, **k: "## Goal\nsynthetic summary"
    return c

if __name__ == "__main__":
    n = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "compress"
    msgs = transcript(n, 1)
    c = make()
    t = time.perf_counter()
    pr = cProfile.Profile(); pr.enable()
    if mode == "compress":
        out = c.compress(copy.deepcopy(msgs), force=True)
    else:
        out = c.prune_tool_results_only(copy.deepcopy(msgs))
    pr.disable()
    print("rows", len(msgs), "elapsed", time.perf_counter() - t)
    pstats.Stats(pr).sort_stats(os.environ.get("SORT","cumulative")).print_stats(35)
