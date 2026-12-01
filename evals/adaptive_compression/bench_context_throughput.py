"""Measure prefill/decode throughput of a local Ollama model at increasing context sizes.

Optional diagnostic for choosing ``compression.adaptive`` thresholds on a given machine; it is not
part of the test suite and never runs automatically. Every figure comes from Ollama's own counters on
the native ``/api/chat`` endpoint (``prompt_eval_count``/``prompt_eval_duration`` for prefill,
``eval_count``/``eval_duration`` for decode, ``load_duration``), never from wall-clock division.

For each context level the script sends one COLD request (a unique nonce at the very start of the
prompt defeats KV-cache reuse, so the whole prompt is prefilled) and, unless ``--no-warm``, one WARM
request (the identical prompt again, so the prefix is served from the cache and decode runs at the
same context). Levels above the model's effective window (``/api/ps`` ``context_length``, else
``--num-ctx``) or ``--max-context`` are skipped and reported as skipped.

Requests reuse the loaded runner's ``context_length`` as ``num_ctx`` so the benchmark never forces a
model reload with a different window. Results go to JSON (full records + environment) and CSV.

Example::

    python evals/adaptive_compression/bench_context_throughput.py \\
        --model inkling-2-mini:26b-a5b-nvfp4 --levels 8192,16384,32768,65536 \\
        --max-context 65536 --num-predict 192 --out bench-results/inkling
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any

DEFAULT_LEVELS = (8192, 16384, 32768, 65536, 98304, 131072, 163840, 196608, 229376)
_WORDS = (
    "river stone lantern orbit maple quartz harbor violet signal canyon ember meadow copper falcon "
    "glacier pepper ribbon saddle thunder walnut anchor bramble cinder dune fjord gravel hollow iris "
    "juniper kelp lagoon marble nectar oasis pebble quiver ridge spruce tundra umber valley willow"
).split()


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 3600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def environment(host: str, model: str) -> dict[str, Any]:
    """Hardware, runtime and model facts reported by the OS and Ollama (nothing assumed)."""
    env: dict[str, Any] = {
        "platform": platform.platform(), "machine": platform.machine(),
        "hw_model": _sysctl("hw.model"), "cpu": _sysctl("machdep.cpu.brand_string"),
        "memory_bytes": int(_sysctl("hw.memsize") or 0) or None,
    }
    try:
        env["ollama_version"] = _http_json(f"{host}/api/version", timeout=10).get("version")
    except (OSError, ValueError) as exc:  # diagnostic: record why instead of failing the run
        env["ollama_version_error"] = str(exc)
    try:
        show = _http_json(f"{host}/api/show", {"model": model}, timeout=30)
        details = show.get("details") or {}
        env["model_details"] = {k: details.get(k) for k in ("format", "family", "parameter_size", "quantization_level")}
        info = show.get("model_info") or {}
        env["advertised_context_length"] = next((v for k, v in info.items() if k.endswith(".context_length")), None)
    except (OSError, ValueError) as exc:
        env["model_show_error"] = str(exc)
    return env


def loaded_runner(host: str, model: str) -> dict[str, Any] | None:
    """The ``/api/ps`` entry for ``model`` (size, size_vram, context_length, runner), if loaded."""
    for entry in _http_json(f"{host}/api/ps", timeout=10).get("models", []):
        if entry.get("name") == model or entry.get("model") == model:
            return {k: entry.get(k) for k in ("size", "size_vram", "context_length", "runner", "expires_at")}
    return None


def filler(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(_WORDS) for _ in range(n_words))


def build_prompt(target_tokens: int, words_per_token: float, nonce: str) -> list[dict[str, str]]:
    body = filler(max(16, int(target_tokens * words_per_token)), seed=target_tokens)
    return [
        {"role": "system", "content": f"Benchmark run {nonce}. Read the notes, then answer briefly."},
        {"role": "user", "content": f"Notes:\n{body}\n\nWrite a numbered list of 40 short facts about rivers."},
    ]


def run_request(host: str, model: str, messages: list[dict[str, str]], num_ctx: int | None,
                num_predict: int) -> dict[str, Any]:
    options: dict[str, Any] = {"temperature": 0, "num_predict": num_predict}
    if num_ctx:
        options["num_ctx"] = num_ctx
    started = time.monotonic()
    resp = _http_json(f"{host}/api/chat", {"model": model, "messages": messages, "stream": False,
                                            "options": options})
    wall = time.monotonic() - started
    ns = 1e9
    pe_n, pe_d = resp.get("prompt_eval_count") or 0, (resp.get("prompt_eval_duration") or 0) / ns
    ev_n, ev_d = resp.get("eval_count") or 0, (resp.get("eval_duration") or 0) / ns
    return {
        "prompt_eval_count": pe_n, "prompt_eval_seconds": round(pe_d, 4),
        "prefill_tokens_per_second": round(pe_n / pe_d, 2) if pe_n and pe_d else None,
        "eval_count": ev_n, "eval_seconds": round(ev_d, 4),
        "decode_tokens_per_second": round(ev_n / ev_d, 2) if ev_n and ev_d else None,
        "load_seconds": round((resp.get("load_duration") or 0) / ns, 4),
        "total_seconds": round((resp.get("total_duration") or 0) / ns, 4),
        # Upper bound on time to first token for a non-streamed call: load + prefill (Ollama counters).
        "time_to_first_token_seconds": round(((resp.get("load_duration") or 0) / ns) + pe_d, 4),
        "client_wall_seconds": round(wall, 4), "done_reason": resp.get("done_reason"),
    }


def calibrate(host: str, model: str, num_ctx: int | None) -> float:
    """Words of filler per prompt token for this tokenizer, from one small request."""
    words = 2000
    rec = run_request(host, model, build_prompt(int(words / 1.0), 1.0, f"cal-{time.time_ns()}"), num_ctx, 1)
    tokens = rec["prompt_eval_count"] or words
    return words / tokens


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default=",".join(map(str, DEFAULT_LEVELS)), help="comma-separated prompt sizes")
    ap.add_argument("--max-context", type=int, default=65536, help="skip levels above this (safety)")
    ap.add_argument("--num-ctx", type=int, default=None, help="window to request when the model is not loaded")
    ap.add_argument("--num-predict", type=int, default=192)
    ap.add_argument("--no-warm", action="store_true", help="skip the warm-cache repeat per level")
    ap.add_argument("--out", default="bench-results/context-throughput")
    args = ap.parse_args(argv)

    host, model = args.host.rstrip("/"), args.model
    runner = loaded_runner(host, model)
    num_ctx = (runner or {}).get("context_length") or args.num_ctx
    env = environment(host, model)
    env.update({"runner_before": runner, "effective_context_length": num_ctx})
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    words_per_token = calibrate(host, model, num_ctx)
    env["words_per_token"] = round(words_per_token, 4)
    records: list[dict[str, Any]] = []
    for level in levels:
        # --max-context caps the prompt size; the loaded window must also fit the generated tokens.
        if level > args.max_context or (num_ctx and level + args.num_predict > num_ctx):
            reason = f"above --max-context {args.max_context} or window {num_ctx}"
            records.append({"level": level, "cache": "-", "skipped": reason})
            print(f"{level:>7}: skipped ({reason})", flush=True)
            continue
        messages = build_prompt(level, words_per_token, f"cold-{time.time_ns()}")
        for cache in ("cold", "warm") if not args.no_warm else ("cold",):
            rec = {"level": level, "cache": cache, **run_request(host, model, messages, num_ctx, args.num_predict)}
            rec["memory_after"] = loaded_runner(host, model)
            records.append(rec)
            print(f"{level:>7} {cache}: prompt={rec['prompt_eval_count']} prefill={rec['prefill_tokens_per_second']} t/s "
                  f"decode={rec['decode_tokens_per_second']} t/s ttft<={rec['time_to_first_token_seconds']}s", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"generated_at": datetime.now(UTC).isoformat(), "model": model, "host": host,
              "num_predict": args.num_predict, "environment": env, "records": records,
              "not_measured": ["compression duration and post-compression throughput (needs a Hermes session; "
                               "the smaller levels approximate the post-compaction context)"]}
    out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    keys = ["level", "cache", "prompt_eval_count", "prefill_tokens_per_second", "eval_count",
            "decode_tokens_per_second", "time_to_first_token_seconds", "load_seconds", "total_seconds", "skipped"]
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
