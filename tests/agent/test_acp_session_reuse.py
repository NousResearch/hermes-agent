"""ACP session reuse: consecutive prompts keep one child/session, dead or idle ones are replaced."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from agent import acp_client as acp_module
from agent.acp_client import ACPClient

_SERVER = '''import json, os, sys

log_path = sys.argv[1]
state = {"model": "model-a"}


def options():
    return [{"id": "model", "category": "model", "currentValue": state["model"],
             "options": [{"value": "model-a"}, {"value": "model-b"}, {"value": "model-c"}]}]


for line in sys.stdin:
    request = json.loads(line)
    method, params = request.get("method"), request.get("params") or {}
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(json.dumps({"method": method, "params": params, "pid": os.getpid()}) + "\\n")
    reply = {"jsonrpc": "2.0", "id": request["id"]}
    if method == "initialize":
        reply["result"] = {"protocolVersion": 1}
    elif method == "session/new":
        reply["result"] = {"sessionId": "s1", "configOptions": options()}
    elif method == "session/set_config_option" and params.get("configId") == "model":
        state["model"] = params.get("value")
        reply["result"] = {"configOptions": options()}
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
            "sessionUpdate": "agent_message_chunk", "content": {"text": "ok"}}}}), flush=True)
        reply["result"] = {"stopReason": "end_turn",
                           "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}
    else:
        reply["result"] = {}
    print(json.dumps(reply), flush=True)
'''


def _client(tmp_path: Path, log: Path) -> tuple[ACPClient, list]:
    script = tmp_path / "reuse_agent.py"
    script.write_text(_SERVER, encoding="utf-8")
    client = ACPClient(command=sys.executable, args=[str(script), str(log)], acp_cwd=str(tmp_path))
    spawned = []
    real_spawn = client._spawn

    def record_spawn():
        proc = real_spawn()
        spawned.append(proc)
        return proc

    client._spawn = record_spawn
    return client, spawned


def _calls(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _prompt(client: ACPClient, model: str = "model-a", *, stream: bool = False):
    result = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "hi"}], stream=stream, timeout=30)
    if stream:
        result = list(result)
        return "".join((c.choices[0].delta.content or "") for c in result if c.choices)
    return result.choices[0].message.content


def test_consecutive_prompts_reuse_one_process_and_one_acp_session(tmp_path):
    log = tmp_path / "calls.jsonl"
    client, spawned = _client(tmp_path, log)
    try:
        assert _prompt(client) == "ok"
        assert _prompt(client, "model-b") == "ok"
        assert _prompt(client, "model-c", stream=True) == "ok"
        calls = _calls(log)
        assert [c["method"] for c in calls].count("initialize") == 1
        assert [c["method"] for c in calls].count("session/new") == 1
        assert [c["method"] for c in calls].count("session/prompt") == 3
        assert len(spawned) == 1 and len({c["pid"] for c in calls}) == 1
        config_values = [c["params"].get("value") for c in calls
                         if c["method"] == "session/set_config_option"]
        assert config_values == ["model-a", "model-b", "model-c"]
        assert all(c["params"].get("sessionId") == "s1" for c in calls
                   if c["method"] == "session/prompt")
    finally:
        client.close()


def test_dead_idle_process_is_replaced_on_next_prompt(tmp_path):
    log = tmp_path / "calls.jsonl"
    client, spawned = _client(tmp_path, log)
    try:
        assert _prompt(client) == "ok"
        assert len(spawned) == 1 and spawned[0].poll() is None
        spawned[0].kill()
        spawned[0].wait(timeout=5)
        assert _prompt(client) == "ok"
        assert len(spawned) == 2
        assert spawned[1].poll() is None
        assert [c["method"] for c in _calls(log)].count("session/prompt") == 2
    finally:
        client.close()


def test_idle_session_is_reaped_after_ttl(tmp_path, monkeypatch):
    monkeypatch.setattr(acp_module, "_ACP_SESSION_IDLE_TTL_SECONDS", 0.05)
    log = tmp_path / "calls.jsonl"
    client, spawned = _client(tmp_path, log)
    try:
        assert _prompt(client) == "ok"
        assert spawned[0].poll() is None
        deadline = time.monotonic() + 5
        while spawned[0].poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert spawned[0].poll() is not None, "idle ACP child was not reaped after TTL"
        assert client.is_closed is True
    finally:
        client.close()
