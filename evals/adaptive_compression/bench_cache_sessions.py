"""Prefix-cache benchmark for a local OpenAI-compatible server (Ollama ``/v1``, llama.cpp).

Complements ``bench_context_throughput.py`` (single cold/warm prompts on Ollama's native API) with the
patterns that decide real agent latency, measured through the same endpoint Hermes uses
(``/v1/chat/completions``, streaming with ``include_usage``):

- ``cold``    a fresh prompt (nothing cached)
- ``warm``    the identical prompt again (full prefix hit)
- ``grow``    the conversation grows by ``--step`` tokens per turn (+1 turn, like an agent loop)
- ``switch``  session A, an unrelated session B, then A + 1 turn (does A's cache survive B?)
- ``pair``    two sessions sending at the same time (server-side serialization / eviction)

Per request it records prompt and cached tokens, the uncached prefill rate (cache hits excluded, see
``agent.adaptive_compression.telemetry.uncached_prefill``), time to first streamed delta (content or
reasoning) and decode rate. Results go to ``<out>-<timestamp>.jsonl`` and ``.csv``.

Prompts are synthetic filler (no user data). Large levels take minutes: run it when the server is idle.

Example::

    python evals/adaptive_compression/bench_cache_sessions.py --model inkling-2-mini:26b-a5b-nvfp4 \\
        --scenarios cold,warm,grow,switch,pair --base 32000 --step 6000 --turns 4
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.adaptive_compression.telemetry import uncached_prefill

_WORDS = "alpha beta gamma delta river stone cloud metric kernel vector cache window token buffer layer".split()
SYSTEM = {"role": "system", "content": "You are a terse assistant. Reply with one short sentence."}


def filler(n_words: int, seed: int) -> str:
    rnd = random.Random(seed)
    return " ".join(rnd.choice(_WORDS) for _ in range(max(0, n_words)))


def parse_stream(lines: Iterable[bytes], t0: float, clock=time.time) -> dict[str, Any]:
    """Fold SSE lines into ``{text, usage, timings, ttft_s}`` (pure apart from ``clock``)."""
    out: dict[str, Any] = {"text": "", "usage": None, "timings": None, "ttft_s": None}
    for raw in lines:
        line = raw.strip()
        if not line.startswith(b"data:") or line == b"data: [DONE]":
            continue
        data = json.loads(line[5:])
        for choice in data.get("choices") or []:
            delta = choice.get("delta") or {}
            if out["ttft_s"] is None and (delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content")):
                out["ttft_s"] = clock() - t0
            out["text"] += delta.get("content") or ""
        if data.get("usage"):
            out["usage"], out["timings"] = data["usage"], data.get("timings") or data["usage"].get("timings")
    return out


def summarize(scenario: str, tag: str, result: dict[str, Any], wall: float) -> dict[str, Any]:
    usage, timings = result.get("usage") or {}, result.get("timings") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    uncached, prefill_s = uncached_prefill(timings, prompt, cached)
    pred_n, pred_ms = timings.get("predicted_n"), timings.get("predicted_ms")
    return {
        "scenario": scenario, "tag": tag, "ts": time.strftime("%H:%M:%S"), "prompt_tokens": prompt,
        "cached_tokens": cached, "cache_hit_ratio": round(cached / prompt, 3) if prompt else None,
        "uncached_tokens": uncached, "prefill_s": round(prefill_s, 2) if prefill_s else None,
        "uncached_prefill_tps": round(uncached / prefill_s, 1) if prefill_s and uncached >= 256 else None,
        "reported_prefill_tps": round(timings["prompt_n"] / timings["prompt_ms"] * 1000, 1)
        if timings.get("prompt_n") and timings.get("prompt_ms") else None,
        "ttft_s": round(result["ttft_s"], 2) if result.get("ttft_s") is not None else None,
        "decode_tps": round(pred_n / pred_ms * 1000, 1) if pred_n and pred_ms else None,
        "wall_s": round(wall, 2),
    }


class Bench:
    def __init__(self, host: str, model: str, max_tokens: int, max_context: int) -> None:
        self.url = host.rstrip("/") + "/v1/chat/completions"
        self.model, self.max_tokens, self.max_context = model, max_tokens, max_context
        self.rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def call(self, scenario: str, tag: str, messages: list[dict[str, str]]) -> str:
        approx = sum(len(m["content"].split()) for m in messages)
        if approx > self.max_context:
            raise SystemExit(f"{tag}: ~{approx} tokens exceeds --max-context {self.max_context}")
        body = json.dumps({"model": self.model, "messages": messages, "stream": True, "temperature": 0,
                           "max_tokens": self.max_tokens, "stream_options": {"include_usage": True}}).encode()
        t0 = time.time()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as resp:
            result = parse_stream(resp, t0)
        row = summarize(scenario, tag, result, time.time() - t0)
        with self._lock:
            self.rows.append(row)
        print(json.dumps(row), flush=True)
        return result["text"] or "ok"


def conversation(base: int, seed: int) -> list[dict[str, str]]:
    return [SYSTEM, {"role": "user", "content": f"Context {seed}: {filler(base, seed)}\nOne sentence."}]


def grow(conv: list[dict[str, str]], reply: str, step: int, seed: int) -> None:
    conv += [{"role": "assistant", "content": reply},
             {"role": "user", "content": f"Turn {seed}: {filler(step, seed)}\nOne sentence."}]


def run(bench: Bench, scenarios: list[str], base: int, step: int, turns: int, nonce: int) -> None:
    if "cold" in scenarios or "warm" in scenarios:
        conv = conversation(base, nonce)
        bench.call("cold", "cold", conv)
        if "warm" in scenarios:
            bench.call("warm", "warm", conv)
    if "grow" in scenarios:
        conv = conversation(base, nonce + 1)
        reply = bench.call("grow", "grow-0", conv)
        for i in range(1, turns + 1):
            grow(conv, reply, step, nonce + 100 + i)
            reply = bench.call("grow", f"grow-{i}", conv)
    if "switch" in scenarios:
        a = conversation(base, nonce + 2)
        reply = bench.call("switch", "A", a)
        bench.call("switch", "B", conversation(max(base // 2, 1000), nonce + 3))
        grow(a, reply, step, nonce + 200)
        bench.call("switch", "A+1", a)
    if "pair" in scenarios:
        convs = [conversation(base, nonce + 4), conversation(base, nonce + 5)]
        replies = ["ok", "ok"]
        for turn in range(2):
            threads = []
            for idx in range(2):
                if turn:
                    grow(convs[idx], replies[idx], step, nonce + 300 + 10 * idx + turn)

                def work(i: int = idx, t: int = turn) -> None:
                    replies[i] = bench.call("pair", f"S{i + 1}-t{t}", convs[i])

                threads.append(threading.Thread(target=work))
            for th in threads:
                th.start()
            for th in threads:
                th.join()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenarios", default="cold,warm,grow,switch,pair")
    ap.add_argument("--base", type=int, default=32_000, help="words in the first prompt (~tokens)")
    ap.add_argument("--step", type=int, default=6_000, help="words added per turn")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=160_000, help="refuse prompts above this (safety)")
    ap.add_argument("--out", default="bench-results/cache-sessions")
    args = ap.parse_args(argv)
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    bench = Bench(args.host, args.model, args.max_tokens, args.max_context)
    try:
        run(bench, scenarios, args.base, args.step, args.turns, nonce=time.time_ns() % 1_000_000)
    finally:
        if bench.rows:
            stem = Path(f"{args.out}-{time.strftime('%Y%m%d-%H%M%S')}")
            stem.parent.mkdir(parents=True, exist_ok=True)
            stem.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in bench.rows))
            with stem.with_suffix(".csv").open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(bench.rows[0]))
                writer.writeheader()
                writer.writerows(bench.rows)
            print(f"wrote {stem}.jsonl/.csv", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
