r"""/execute in one Desktop chat: the chat's model plans, a named executor preset runs the accepted plan.

Spend-free and scripted. The chat (planner) stays on the rig's fake model. The scenario starts its own
loopback executor model in this process, which answers every executor request with one claim per
requirement, adds it to the leg's config as ``delegation.executors.fast`` and writes a three-step plan
into the leg home. In ONE chat it sends a message, proposes, rejects, proposes again, accepts and reads
``/execute status``; the slash commands go through Desktop's slash.exec to the leg's gateway owner
(gateway/session_commands.py). Main has no /execute, so its leg records the refusal::

    just desktop-rig shoot scripts/desktop_rig/scenarios/execute_named_executor.py \
        --expect "head.proposed=True" --expect "head.executor_calls_after_reject=0" \
        --expect "head.finished=True" --expect "head.executor_models=exec-model" \
        --expect "head.same_chat=True"
"""

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAN = """# Greeting helper

1. Add `greet(name)` to `app.py` returning `"hi " + name`
2. Add `tests/test_app.py` asserting `greet("bo") == "hi bo"`
3. Run `python -m pytest tests/test_app.py` and expect `1 passed`
"""
CHAT_TEXT = "document.querySelector('main')?.innerText ?? document.body.innerText"


class _Executor(BaseHTTPRequestHandler):
    """The scripted executor model: claim JSON for executor turns, plain text otherwise."""
    calls: list = []

    def log_message(self, format, *args):
        pass

    def _reply(self, body: dict, text: str) -> None:
        model = body.get("model") or "exec-model"
        usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
        if body.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": model}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)]
            data = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
            ctype = "text/event-stream"
        else:
            data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": model, "usage": usage,
                               "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                            "finish_reason": "stop"}]}).encode()
            ctype = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        data = json.dumps({"object": "list", "data": [{"id": "exec-model", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        text = json.dumps(body.get("messages") or [])
        _Executor.calls.append(body.get("model"))
        if "Requirements to report on" in text:
            ids = sorted(set(re.findall(r"\\n(R\d+): ", text)), key=lambda s: int(s[1:]))  # the requirement rows
            claims = {"requirements": [{"id": i, "status": "done", "evidence": f"{i}: scripted executor"} for i in ids],
                      "summary": "scripted executor finished"}
            return self._reply(body, json.dumps(claims))
        return self._reply(body, "ok")


def _start_executor() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Executor)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]


def _seed(leg, port: int):
    home = leg.out_dir.parent / "legs" / leg.name / "home" / ".hermes"
    config = home / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    if "executors:" not in text:  # a re-shoot on the same `up` keeps the first seed's block
        text += ("delegation:\n  executors:\n    fast:\n      provider: custom\n"
                 f"      base_url: http://127.0.0.1:{port}/v1\n      model: exec-model\n      api_key: fake\n")
    else:
        text = re.sub(r"base_url: http://127\.0\.0\.1:\d+/v1\n      model: exec-model",
                      f"base_url: http://127.0.0.1:{port}/v1\n      model: exec-model", text)
    config.write_text(text, encoding="utf-8")
    plan = home / "rig-plans" / f"greet-{int(time.time())}.md"
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(PLAN, encoding="utf-8")
    return plan


def _send(leg, text: str) -> None:
    leg.wait_for("!!document.querySelector('[contenteditable=true], textarea')", 60, "composer")
    leg.eval("(() => { const e = document.querySelector('[contenteditable=true]') || document.querySelector('textarea');"
             " e.focus(); return true })()")
    leg.cdp("Input.insertText", text=text)
    time.sleep(0.5)
    for kind in ("keyDown", "keyUp"):  # Escape closes slash completions so Enter submits
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13)
    time.sleep(1.0)


def _wait_chat(leg, needle: str, timeout: float, what: str) -> bool:
    try:
        leg.wait_for(f"({CHAT_TEXT}).includes({json.dumps(needle)})", timeout, what)
        return True
    except TimeoutError:  # main's leg has no /execute: record the miss instead of aborting the shoot
        return False


def run(leg):
    _Executor.calls = []
    port = _start_executor()
    plan = _seed(leg, port)
    leg.goto("/")
    leg.dismiss_first_run()
    token = f"r{int(time.time())}"
    _send(leg, f"plan the greeting helper {token}")
    leg.wait_for(f"({CHAT_TEXT}).includes('done')", 120, "the planner's reply")
    chat_id = leg.eval("location.hash.slice(2).split('?')[0]")

    _send(leg, f"/execute {plan} --with fast")
    proposed = _wait_chat(leg, "Nothing has started", 60, "the proposal")
    leg.record("proposed", proposed)
    leg.shot("1-proposed")
    if not proposed:
        leg.record("main_reply", leg.eval(CHAT_TEXT)[-400:])
        return

    _send(leg, "/execute reject")
    _wait_chat(leg, "No executor was started", 60, "the rejection")
    time.sleep(2)
    leg.record("executor_calls_after_reject", len(_Executor.calls))
    leg.shot("2-rejected")

    _send(leg, f"/execute {plan} --with fast")
    _wait_chat(leg, "Nothing has started", 60, "the second proposal")
    _send(leg, "/execute accept")
    _wait_chat(leg, "Executor 'fast' (custom/exec-model) started", 60, "the executor start")
    leg.shot("3-accepted")

    deadline = time.time() + 120
    finished = False
    while time.time() < deadline and not finished:
        time.sleep(5)
        _send(leg, "/execute status")
        finished = _wait_chat(leg, "State: finished", 10, "the executor to finish")
    leg.record("finished", finished)
    leg.record("executor_models", ",".join(sorted({m for m in _Executor.calls if m})))
    leg.record("same_chat", leg.eval("location.hash.slice(2).split('?')[0]") == chat_id)
    leg.record("status_text", leg.eval(CHAT_TEXT)[-600:])
    leg.shot("4-status")
