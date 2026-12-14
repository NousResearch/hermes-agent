"""One benchmark case in a fresh process: time the token estimator on a public fixture.

usage: python bench_case.py <repo_root> <shape> <reps>
Prints one JSON line: {"median_s", "results"}. ``results`` holds every value a timed call returned
(kept while timing, compared by the driver after the clock stops), so parity covers the measured calls.
"""
import json
import os
import statistics
import sys
import time

repo, shape, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, repo)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture import api_copy, build_messages, build_ordinary, build_tools

from agent import model_metadata as mm
from agent import model_metadata_token_memo as memo

PROMPT = "You are a helpful agent."
tools = build_tools()
if shape == "ordinary-50":  # an ordinary chat: the last row is new every turn, the rest are memo hits
    hist = build_ordinary()
elif shape == "single":  # one warm plain-text message
    hist = [{"role": "user", "content": "Can you check the date on that file?"}]
else:  # warm-<turns> / cold-<turns>: the long synthetic session (stress)
    hist = build_messages(int(shape.split("-")[1]))

times, results = [], []
for rep in range(reps):
    msgs = api_copy(hist)  # fresh shallow copies, shared strings: exactly the per-iteration loop shape
    if shape.startswith("cold"):
        memo._MSG_TOKENS_CACHE.clear()
    if shape == "ordinary-50":
        msgs[-1]["content"] = f"turn {rep}: {msgs[-1]['content']}"
    t0 = time.perf_counter()
    if shape == "single":
        out = mm.estimate_messages_tokens_rough(msgs)
    else:
        out = mm.estimate_request_tokens_rough(msgs, system_prompt=PROMPT, tools=tools)
    times.append(time.perf_counter() - t0)
    results.append(out)
print(json.dumps({"median_s": statistics.median(times), "results": results}))
