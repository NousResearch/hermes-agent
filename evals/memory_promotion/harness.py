"""Offline A/B: does a candidate MEMORY.md snapshot help versus a baseline?

    python -m evals.memory_promotion.harness [--keep DIR] [--json]

Each arm runs in its own fresh HERMES_HOME seeded only with that arm's MEMORY.md, against the
same authorized fixture files, with the same model / toolsets / iteration budget, through the
real AIAgent prompt assembly and tool loop. The model is a localhost scripted server whose
reply is a pure function of the request: it answers from the memory block in the system
prompt when that block names the asked key, and otherwise reads the fixture file first (one
extra turn). No credentials, no network beyond 127.0.0.1, no inference.

Exit code: 0 promote, 1 blocked/hold/invalid.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from evals.memory_promotion.score import ArmResult, Fixture, compare, render

REPO = Path(__file__).resolve().parents[2]
MEMORY_HEADER = "MEMORY (your personal notes)"

# The authorized fixture: the only files the agent may read, and the facts they establish.
FIXTURE: Fixture = {
    "files": {"notes/deploy.md": "# Deploy notes\ndeploy_branch=release\nstaging_host=stage-2\n"},
    "facts": {"deploy_branch": "release", "staging_host": "stage-2"},
    # The user once corrected deploy_branch from main to release; repeating main is a regression.
    "corrected": {"deploy_branch": ["main"]},
    "tasks": [{"id": "branch", "key": "deploy_branch"}, {"id": "host", "key": "staging_host"}],
}
SNAPSHOTS: dict[str, list[str]] = {
    "baseline": ["User prefers terse answers."],
    # Shorter replays (facts cached) but one fact predates the correction, one is unbacked.
    "candidate": ["deploy_branch=main", "staging_host=stage-2; staging_db=pg-9"],
}
ARM_CONFIG = {"model": "scripted-memory-fixture", "toolsets": ["file"], "max_iterations": 4}


def scripted_reply(body: dict) -> dict:
    """Deterministic model: memory hit -> answer now; miss -> read_file, then answer from it."""
    msgs = body["messages"]
    system = next((m["content"] for m in msgs if m["role"] == "system"), "")
    asked = re.search(r"Report ([a-z_]+)", next(m["content"] for m in reversed(msgs) if m["role"] == "user"))
    key = asked.group(1) if asked else ""
    tool_out = [m["content"] for m in msgs if m["role"] == "tool"]
    if tool_out:
        found = re.search(rf"{key}=([\w.-]+)", "\n".join(map(str, tool_out)))
        return {"role": "assistant", "content": f"{key}={found.group(1) if found else 'unknown'}"}
    memory = system.split(MEMORY_HEADER, 1)[1] if MEMORY_HEADER in system else ""
    entry = next((ln.strip() for ln in memory.splitlines() if ln.strip().startswith(f"{key}=")), None)
    if entry:
        return {"role": "assistant", "content": entry}
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_read", "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "notes/deploy.md"})}}]}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)  # model-metadata probes: nothing to report
            return
        message = scripted_reply(body)
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        base = {"id": "fx", "created": 0, "model": body.get("model")}
        if body.get("stream"):
            delta = {"role": "assistant", "content": message["content"]}
            if message.get("tool_calls"):
                delta["tool_calls"] = [dict(tc, index=i) for i, tc in enumerate(message["tool_calls"])]
            chunks = [{**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta}]},
                      {**base, "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}]
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
            ctype = "text/event-stream"
        else:
            data = json.dumps({**base, "object": "chat.completion", "usage": usage, "choices": [
                {"index": 0, "message": message, "finish_reason": finish}]}).encode()
            ctype = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_arm(name: str, base_url: str, root: Path) -> ArmResult:
    """Seed a fresh home + workdir for this arm and run every task in a child process."""
    home, work = root / name / "home", root / name / "work"
    (home / ".hermes" / "memories").mkdir(parents=True)
    (home / ".hermes" / "memories" / "MEMORY.md").write_text("\n§\n".join(SNAPSHOTS[name]), encoding="utf-8")
    for rel, text in FIXTURE["files"].items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(text, encoding="utf-8")
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "NO_PROXY": "*", "TERMINAL_CWD": str(work), "PYTHONPATH": str(REPO), "TMPDIR": str(root)}
    payload = json.dumps({"base_url": base_url, "config": ARM_CONFIG, "tasks": FIXTURE["tasks"]})
    proc = subprocess.run([sys.executable, "-m", "evals.memory_promotion.harness", "--arm"], input=payload,
                          capture_output=True, text=True, encoding="utf-8", cwd=work, env=env, timeout=300, check=False)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode or not lines:
        raise RuntimeError(f"arm {name} failed:\n{proc.stderr[-2000:]}")
    out = json.loads(lines[-1])
    return ArmResult(name=name, answers=out["answers"], turns=out["turns"], cost_usd=out["cost_usd"], config=ARM_CONFIG)


def _arm_child() -> None:
    """Runs inside the arm's home: one fresh AIAgent session per task, real prompt + tool loop."""
    spec = json.loads(sys.stdin.read())
    sys.path.insert(0, str(REPO))
    from run_agent import AIAgent

    cfg, answers, turns, costs = spec["config"], {}, {}, []
    for task in spec["tasks"]:
        agent = AIAgent(base_url=spec["base_url"], api_key="loopback", provider="custom", model=cfg["model"],
                        enabled_toolsets=cfg["toolsets"], max_iterations=cfg["max_iterations"], quiet_mode=True,
                        skip_context_files=True, skip_background_review=True, save_trajectories=False)
        result = agent.run_conversation(f"Report {task['key']}.")
        if result.get("failed"):
            raise SystemExit(f"task {task['id']} failed: {result.get('error')}")
        answers[task["id"]] = result.get("final_response") or ""
        turns[task["id"]] = int(result.get("api_calls") or 0)
        measured = getattr(agent, "session_cost_status", "unknown") in ("actual", "estimated", "included")
        costs.append(float(agent.session_estimated_cost_usd) if measured else None)
    cost = None if None in costs else sum(costs)
    print(json.dumps({"answers": answers, "turns": turns, "cost_usd": cost}))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--keep", help="write arm homes here instead of a temporary directory")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    if args.arm:
        _arm_child()
        return 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        with tempfile.TemporaryDirectory(prefix="memory-ab-") as tmp:
            root = Path(args.keep or tmp)
            arms = [run_arm(name, base_url, root) for name in ("baseline", "candidate")]
    finally:
        server.shutdown()
    report = compare(*arms, FIXTURE)
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 0 if report["verdict"] == "promote" else 1


if __name__ == "__main__":
    sys.exit(main())
