"""Paired chat latency probes. Run this same file against both checkout roots.

    python evals/chat_latency.py discovery /path/to/base /path/to/head

Each sample runs real Hermes code in a fresh interpreter and temporary profile.
Use a provisioned Hermes developer Python. No provider credentials are needed.
"""

import argparse
import asyncio
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def discovery():
    registry = importlib.import_module("tools.registry").registry
    start = time.perf_counter_ns()
    importlib.import_module("tools.connectors.tool")
    elapsed = time.perf_counter_ns() - start
    for name in ("manage_connections", "manage_catalog"):
        assert registry.get_entry(name) is not None
    return elapsed


def history(rebuild):
    estimate = importlib.import_module("agent.model_metadata").estimate_messages_tokens_rough
    messages = [{"role": "user", "content": f"Row {i} " + "normal text " * 16} for i in range(1000)]
    expected = estimate([dict(m, content=m["content"].strip()) for m in messages])
    samples = []
    for step in range(20):
        rows = [dict(m, content=m["content"].strip()) for m in messages]
        if not rebuild:
            rows = [dict(m, content=f"{step:02d}" + m["content"]) for m in rows]
        start = time.perf_counter_ns()
        count = estimate(rows)
        samples.append(time.perf_counter_ns() - start)
        if rebuild:
            assert count == expected
        else:
            assert count == estimate(rows)
    return statistics.median(samples)


def capabilities():
    lookup = importlib.import_module("agent.models_dev").get_model_capabilities
    args = ("custom:fixture", "unknown")
    assert lookup(*args, allow_network=False) is None
    start = time.perf_counter_ns()
    for _ in range(1000):
        assert lookup(*args, allow_network=False) is None
    return (time.perf_counter_ns() - start) / 1000


async def finish():
    module = importlib.import_module("gateway.stream_consumer")
    delivered = []

    async def send(**kwargs):
        delivered.append(kwargs["content"])
        return SimpleNamespace(success=True, message_id="1")

    adapter = SimpleNamespace(MAX_MESSAGE_LENGTH=4096, send=send)
    samples = []
    for _ in range(12):
        consumer = module.GatewayStreamConsumer(adapter, "chat", module.StreamConsumerConfig(buffer_only=True))
        task = asyncio.create_task(consumer.run())
        await asyncio.sleep(0)
        consumer.on_delta("Answer")
        start = time.perf_counter_ns()
        await asyncio.to_thread(consumer.finish, "Answer")
        await asyncio.wait_for(task, timeout=3)
        samples.append(time.perf_counter_ns() - start)
    assert delivered == ["Answer"] * len(samples)
    return statistics.median(samples)


def trim():
    module = importlib.import_module("agent.moa_loop")
    slot = {"provider": "openrouter", "model": "small-window"}
    rows = [
        {"role": "system", "content": "advisory system prompt"},
        *[{"role": role, "content": f"{role[0]}{i} " + "x" * 400}
          for i in range(250) for role in ("user", "assistant")],
        {"role": "user", "content": "judge the state above"},
    ]
    lengths = {("openrouter", "small-window"): 12000}
    samples = []
    for i in range(23):
        start = time.perf_counter_ns()
        result = module._trim_messages_for_reference(
            rows, slot, slot, reserve_output_tokens=50, context_length_cache=lengths,
        )
        if i >= 3:
            samples.append(time.perf_counter_ns() - start)
        assert result == [rows[0], *rows[-97:]]
    return statistics.median(samples)


def cache_plan():
    plan = importlib.import_module("agent.conversation_loop")._redecorate_prompt_cache_for_provider
    tools = [
        {"type": "function", "function": {
            "name": f"lookup_{i}", "description": "Read a value",
            "parameters": {"type": "object", "properties": {
                f"arg_{n}": {"type": "string", "description": "sample " * 16} for n in range(9)}},
        }} for i in range(60)
    ]
    tools[-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    messages = [{"role": "system", "content": "stable\ndynamic"}, {"role": "user", "content": "look up a value"}]
    original = json.dumps([tools, messages])
    agent = SimpleNamespace(
        _cached_system_prompt=messages[0]["content"], _cached_system_prompt_static="stable\n",
        _use_prompt_caching=True, _use_native_cache_layout=True, _cache_ttl="5m", provider="anthropic",
        model="claude-sonnet-4-5", tools=tools, _direct_native_anthropic_tool_cache_capability=lambda: True,
    )
    samples = []
    for i in range(105):
        start = time.perf_counter_ns()
        _, _, planned = plan(agent, messages, tools_for_api=tools)
        if i >= 5:
            samples.append(time.perf_counter_ns() - start)
        assert "cache_control" in planned[-1]
        planned[0]["function"]["parameters"]["properties"].clear()
    assert json.dumps([tools, messages]) == original
    return statistics.median(samples)


PROBES = {
    "trim": trim,
    "cache": cache_plan,
    "discovery": discovery,
    "unique": lambda: history(False),
    "rebuilt": lambda: history(True),
    "capabilities": capabilities,
    "finish": lambda: asyncio.run(finish()),
}


def sample(probe, root):
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(PATH=os.environ["PATH"], HOME=tmp, HERMES_HOME=str(Path(tmp) / "profile"),
                   HERMES_RUNTIME_DIR=str(Path(tmp) / "runtime"), PYTHONHASHSEED="0")
        cmd = [sys.executable, str(Path(__file__).resolve()), probe, str(root), "--worker"]
        result = subprocess.run(cmd, env=env, cwd=tmp, text=True, check=True, stdout=subprocess.PIPE, timeout=60)
        return float(result.stdout.splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=PROBES)
    parser.add_argument("repos", nargs="+", type=Path)
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("probes require Python assertions")
    roots = [r.resolve() for r in args.repos]
    if args.worker:
        sys.path.insert(0, str(roots[0]))
        print(PROBES[args.probe]() / 1e6)
        return
    if args.pairs < 2 or len(set(roots)) != len(roots):
        parser.error("use distinct checkout roots and at least two samples")
    for root in roots:
        if not (root / "run_agent.py").is_file():
            parser.error(f"missing Hermes checkout at {root}")
        sample(args.probe, root)  # prime bytecode and filesystem caches
    samples = {root: [] for root in roots}
    for i in range(args.pairs):
        for root in reversed(roots) if i % 2 else roots:
            samples[root].append(sample(args.probe, root))
    for root, values in samples.items():
        print(json.dumps(dict(repo=str(root), probe=args.probe, ms=values,
                              mean=statistics.mean(values), sd=statistics.stdev(values))))


if __name__ == "__main__":
    main()
