"""cProfile the token estimator on the public long-session fixture.

usage: python evals/evo_tok/profile.py [n_turns] [warm|cold]
"""
import cProfile
import os
import pstats
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(__file__))
from fixture import api_copy, build_messages, build_tools

from agent import model_metadata as mm
from agent import model_metadata_token_memo as memo

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
mode = sys.argv[2] if len(sys.argv) > 2 else "warm"
hist = build_messages(n)
tools = build_tools()
mm.estimate_request_tokens_rough(api_copy(hist), tools=tools)
pr = cProfile.Profile()
pr.enable()
for _ in range(20):
    if mode == "cold":
        memo._MSG_TOKENS_CACHE.clear()
    mm.estimate_request_tokens_rough(api_copy(hist), tools=tools)
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
