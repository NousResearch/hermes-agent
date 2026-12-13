"""One benchmark case in a fresh process: time the token estimator on the public fixture.

usage: python bench_case.py <repo_root> <n_turns> <warm|cold|small> <reps>
Prints one JSON line: {"median_s", "total", "per_msg"} where ``total``/``per_msg`` are the
estimates (parity is checked across arms by the driver).
"""
import json
import os
import statistics
import sys
import time

repo, n, mode, reps = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
sys.path.insert(0, repo)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture import api_copy, build_messages, build_tools

from agent import model_metadata as mm
from agent import model_metadata_token_memo as memo

hist = build_messages(n)
tools = build_tools()
per_msg = [mm.estimate_messages_tokens_rough([m]) for m in api_copy(hist)]
memo._MSG_TOKENS_CACHE.clear()
total = mm.estimate_request_tokens_rough(api_copy(hist), system_prompt="You are a helpful agent.", tools=tools)
times = []
for _ in range(reps):
    msgs = api_copy(hist)  # fresh shallow copies, shared strings: exactly the per-iteration loop shape
    if mode == "cold":
        memo._MSG_TOKENS_CACHE.clear()
    t0 = time.perf_counter()
    if mode == "small":
        for m in msgs[:4]:
            mm.estimate_messages_tokens_rough([m])
    else:
        mm.estimate_request_tokens_rough(msgs, system_prompt="You are a helpful agent.", tools=tools)
    times.append(time.perf_counter() - t0)
print(json.dumps({"median_s": statistics.median(times), "total": total, "per_msg_sum": sum(per_msg),
                  "per_msg_hash": hash(tuple(per_msg))}))
