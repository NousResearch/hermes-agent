"""A subagent's skill change waits for the user; the chat's own agent follows ``skills.write_approval``."""

import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.gateway.fixtures.local_recovery_probe import CHILD_ENV_KEYS, daemon

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL = "---\nname: staged-probe\ndescription: Use when probing. Probe.\n---\n# Probe\n"
CHILD_GOAL = "SKILL_WRITER: save what you learned as a skill."


def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_" + name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def _run_chat(tmp_path, writer):
    """Real parser, CLI, agent loops, delegate_task and skill_manage; only inference is synthetic.
    Returns (process result, skill_manage tool results the model saw, provider errors)."""
    home = tmp_path / "profile"
    home.mkdir()
    write = _call("skill_manage", {"action": "create", "name": "staged-probe", "content": SKILL})
    first = {"subagent": _call("delegate_task", {"tasks": [{"goal": CHILD_GOAL}]}), "main": write}[writer]
    seen, errors = [], []

    class Provider(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(404)

        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = request.get("messages", [])
                if not messages:
                    self.send_error(404)
                    return
                users = [str(m.get("content", "")) for m in messages if m["role"] == "user"]
                results = [m["content"] for m in messages if m["role"] == "tool"]
                is_child = "SKILL_WRITER" in users[-1]
                if is_child or writer == "main":
                    seen.extend(results)
                if results:
                    message = {"role": "assistant", "content": "CHILD_DONE" if is_child else "PARENT_DONE"}
                else:
                    message = write if is_child else first
                response = {
                    "id": "chatcmpl-local", "object": "chat.completion", "created": 1, "model": "test-model",
                    "choices": [{"index": 0, "message": message,
                                 "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                }
                content_type = "application/json"
                if request.get("stream"):
                    response["object"] = "chat.completion.chunk"
                    delta = dict(message)
                    if "tool_calls" in delta:
                        delta["tool_calls"] = [{**tool, "index": i} for i, tool in enumerate(delta["tool_calls"])]
                    response["choices"][0]["delta"] = delta
                    del response["choices"][0]["message"]
                    raw = ("data: " + json.dumps(response) + "\n\ndata: [DONE]\n\n").encode()
                    content_type = "text/event-stream"
                else:
                    raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as exc:
                errors.append(repr(exc))
                self.send_error(500)

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    (home / "config.yaml").write_text(
        f"model:\n  provider: custom\n  base_url: {url}\n  api_mode: chat_completions\n"
        "gateway:\n  multiplex_profiles: false\n"
        "auxiliary:\n  title_generation:\n    enabled: false\n"
        "memory:\n  memory_enabled: false\n  user_profile_enabled: false\n"
        "skills:\n  write_approval: false\n  creation_nudge_interval: 0\n"
        "terminal:\n  env: local\n  oneshot_completion_wait_seconds: 1\n"
        f"delegation:\n  base_url: {url}\n  api_key: local-test-only\n  model: test-model\n",
        encoding="utf-8",
    )
    query = tmp_path / "query.txt"
    query.write_text("Keep what you learned as a skill.", encoding="utf-8")
    env = hermes_child_env(
        CHILD_ENV_KEYS, HOME=str(tmp_path), USERPROFILE=str(tmp_path), HERMES_HOME=str(home),
        HERMES_MANAGED_DIR=str(tmp_path / "managed"), TERMINAL_CWD=str(tmp_path), OPENAI_BASE_URL=url,
        OPENAI_API_KEY="local-test-only", PYTHONPATH=str(REPO_ROOT), PYTHONDONTWRITEBYTECODE="1", LANG="C.UTF-8",
    )
    command = [
        sys.executable, "-c", "from hermes_cli.main import main; main()", "chat", "-Q",
        "--provider", "custom", "--model", "test-model", "--base-url", url,
        "--toolsets", "delegation,skills", "--ignore-rules", "--query-file", str(query), "--max-turns", "10",
    ]
    try:
        with daemon(REPO_ROOT, home, env, barrier=False):
            result = subprocess.run(command, cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    diagnostic = (result.stdout, result.stderr, seen, errors)
    assert result.returncode == 0 and not errors, diagnostic
    assert "PARENT_DONE" in result.stdout, diagnostic
    return home, [json.loads(r) for r in seen], diagnostic


def _saved(home):
    return sorted(p.parent.name for p in (home / "skills").rglob("SKILL.md") if p.parent.name == "staged-probe")


def test_subagent_skill_write_waits_for_approval_with_the_gate_off(tmp_path, monkeypatch):
    home, results, diagnostic = _run_chat(tmp_path, "subagent")
    assert len(results) == 1 and results[0].get("staged") is True, diagnostic
    assert "/skills pending" in results[0]["message"] and "write_approval is on" not in results[0]["message"]
    assert _saved(home) == [], diagnostic
    pending = [json.loads(p.read_text(encoding="utf-8")) for p in (home / "pending" / "skills").glob("*.json")]
    assert [(r["id"], r["payload"]["name"]) for r in pending] == [(results[0]["pending_id"], "staged-probe")]

    # Nothing is lost: the user's approval saves exactly what the subagent wrote.
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import write_approval_commands as commands
    commands.handle_pending_subcommand("skills", ["approve", pending[0]["id"]])
    assert _saved(home) == ["staged-probe"]
    assert next((home / "skills").rglob("staged-probe/SKILL.md")).read_text(encoding="utf-8") == SKILL
    assert not list((home / "pending" / "skills").glob("*.json"))


def test_main_agent_skill_write_still_follows_the_setting(tmp_path):
    home, results, diagnostic = _run_chat(tmp_path, "main")
    assert len(results) == 1 and results[0].get("success") is True and not results[0].get("staged"), diagnostic
    assert _saved(home) == ["staged-probe"], diagnostic
    assert not list((home / "pending" / "skills").glob("*.json")), diagnostic
