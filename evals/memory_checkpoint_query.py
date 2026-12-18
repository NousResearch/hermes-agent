"""Recall after compression for "continue": real AIAgent, real memory-plugin loader and real compression
against an embedded loopback model (no network, no paid calls).

Usage: HERMES_STATE_DB_GUARD_BYPASS=1 python evals/memory_checkpoint_query.py <tree> <empty scratch dir>
Turn 1 writes a task list through the real todo_list tool, filler turns are compressed away, then the
follow-up asks run on the compressed history. A local keyword-recall plugin opted in with
``reads_checkpoint_query`` holds the unresolved constraint; the session transcript never contained it.
Prints one JSON line per post-compression turn: prompt, the query the opted-in provider searched with,
what it recalled, and whether the model request for that turn carried the unresolved constraint.
"""
import json
import os
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

TREE, ARM = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, TREE)
CONSTRAINT = "users.email must stay nullable until mobile clients 4.2 ship"
REQS: list[dict] = []


def _last_user(msgs):
    for m in reversed(msgs):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return ""


class H(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        msgs = req.get("messages", [])
        names = [t["function"]["name"] for t in req.get("tools") or []]
        last = _last_user(msgs)
        REQS.append({"tools": bool(names), "last_user": last[:4000], "names": names, "body": json.dumps(msgs)})
        msg: dict[str, Any]
        call: dict[str, Any] | None = None
        if names and "rollout" in last and not any(m.get("role") == "tool" for m in msgs):
            todos = [
                {"id": "1", "content": "Migrate the users table to the v2 schema", "status": "in_progress"},
                {"id": "2", "content": "Backfill users.email and drop the legacy column", "status": "pending",
                 "parent": "1"},
            ]
            call = {"id": "c1", "type": "function",
                    "function": {"name": "todo_list", "arguments": json.dumps({"todos": todos})}}
            msg = {"role": "assistant", "content": None, "tool_calls": [call]}
            finish = "tool_calls"
        elif not names:
            msg, finish = {"role": "assistant", "content": "Earlier turns discussed planning work."}, "stop"
        else:
            msg, finish = {"role": "assistant", "content": "Working on it."}, "stop"
        usage = {"prompt_tokens": len(json.dumps(msgs)) // 4, "completion_tokens": 5, "total_tokens": 0}
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            delta: dict[str, Any] = {"role": "assistant"}
            if call:
                delta["tool_calls"] = [{"index": 0, **call}]
            else:
                delta["content"] = msg["content"]
            chunks: list[dict[str, Any]] = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                                            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                                             "usage": usage}]
            for ch in chunks:
                ch.update({"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "fake-model"})
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "fake-model",
                           "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}/v1"


def make_home(name: str) -> Path:
    hh = ARM / name / ".hermes"
    (hh / "plugins" / "ckpt").mkdir(parents=True, exist_ok=True)
    (hh / "config.yaml").write_text(textwrap.dedent(f"""
        model: {{provider: custom, base_url: {BASE}, default: fake-model}}
        memory: {{provider: ckpt}}
        agent: {{api_max_retries: 1}}
        auxiliary:
          title_generation: {{enabled: false}}
          compression: {{provider: custom, base_url: {BASE}, api_key: sk-fake, model: fake-model}}
    """))
    (hh / "plugins" / "ckpt" / "plugin.yaml").write_text("name: ckpt\ndescription: local keyword recall probe\n")
    (hh / "plugins" / "ckpt" / "__init__.py").write_text(textwrap.dedent('''
        import json, os, re
        from agent.memory_provider import MemoryProvider

        NOTES = [
            "Schema constraint: users.email must stay nullable until mobile clients 4.2 ship",
            "Essay style: the user wants British spelling",
            "Pets: the user's cat is called Miso",
        ]

        def stems(t):
            return {w[:5] for w in re.findall(r"[a-z0-9]{3,}", t.lower())} - {"the", "with", "conti", "keep"}

        class Ckpt(MemoryProvider):
            reads_checkpoint_query = True
            @property
            def name(self): return "ckpt"
            def is_available(self): return True
            def initialize(self, session_id="", **kw): self.home = kw.get("hermes_home") or os.environ["HERMES_HOME"]
            def get_tool_schemas(self): return []
            def prefetch(self, query, *, session_id=""):
                hits = [n for n in NOTES if stems(n) & stems(query)]
                with open(os.path.join(self.home, "ckpt.log"), "a") as f:
                    f.write(json.dumps({"query": query, "recalled": hits}) + "\\n")
                return "\\n".join(hits)

        def register(ctx):
            ctx.register_memory_provider(Ckpt())
    '''))
    return hh


def provider_log(hh: Path) -> list:
    p = hh / "ckpt.log"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def run(agent, hh, prompt, history):
    before, n = len(provider_log(hh)), len(REQS)
    res = agent.run_conversation(prompt, conversation_history=history)
    recall = provider_log(hh)[before:]
    main = [r for r in REQS[n:] if r["tools"]]
    return res, {
        "prompt": prompt,
        "provider_query": recall[0]["query"] if recall else None,
        "recalled": recall[0]["recalled"] if recall else [],
        "model_saw_constraint": any(CONSTRAINT in r["body"] for r in main),
        "constraint_in_transcript_content": any(CONSTRAINT in json.dumps(m.get("content")) for m in res["messages"]),
        "constraint_only_in_fields": sorted({k for m in res["messages"] for k, v in m.items() if CONSTRAINT in json.dumps(v)}),
    }


hh_a = make_home("profileA")
os.environ["HERMES_HOME"] = str(hh_a)
os.environ["HOME"] = str(ARM / "profileA")
import run_agent
from agent.conversation_compression import compress_context

print("tree:", run_agent.__file__, file=sys.stderr)
agent = run_agent.AIAgent(model="fake-model", provider="custom", base_url=BASE, api_key="sk-fake", quiet_mode=True,
                          skip_context_files=True, enabled_toolsets=["todo"], session_id="probe-a")
manager = getattr(agent, "_memory_manager", None)
assert manager and manager.providers, "memory plugin did not load"
res = agent.run_conversation("Plan the v2 rollout and track the steps", conversation_history=[])
first_tools = next((r["names"] for r in REQS if r["tools"]), [])
msgs = [m for m in res["messages"] if m.get("role") != "system"]
for i in range(10):
    msgs += [{"role": "user", "content": f"side question {i} " + "x" * 600},
             {"role": "assistant", "content": f"answer {i} " + "y" * 600}]
compressed, _ = compress_context(agent, msgs, "sys", approx_tokens=150000, force=True)
history = [m for m in compressed if m.get("role") != "system"]
todo_items = agent._todo_store.read()  # ty: ignore[missing-attribute]
summary = {
    "todo_tool_offered": "todo_list" in first_tools,
    "open_todos": [t["content"] for t in todo_items if t["status"] != "completed"],
    "messages_before_after_compression": [len(msgs), len(history)],
    "constraint_in_transcript_after_compression": any(CONSTRAINT in json.dumps(m) for m in history),
}
print(json.dumps({"setup": summary}))
for prompt in ("continue the migration", "continue", "thanks!", "write a haiku about autumn", "continue the essay"):
    res, row = run(agent, hh_a, prompt, history)
    history = [m for m in res["messages"] if m.get("role") != "system"]
    print(json.dumps(row))

# A different profile with the same plugin and no open task of its own.
hh_b = make_home("profileB")
os.environ["HERMES_HOME"] = str(hh_b)
other = run_agent.AIAgent(model="fake-model", provider="custom", base_url=BASE, api_key="sk-fake", quiet_mode=True,
                          skip_context_files=True, enabled_toolsets=["todo"], session_id="probe-b")
_, row = run(other, hh_b, "continue the migration", [])
row["prompt"] = "[other profile] " + row["prompt"]
print(json.dumps(row))
srv.shutdown()
