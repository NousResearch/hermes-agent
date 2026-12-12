"""A user correction sent while the thinking-only ladder is running starts a clean ladder.

Users redirect exactly when the model looks stuck thinking. The correction replaces the request
the ladder was working on, but the ladder state survived the restart: the correction went out with
the previous request's queued hint ("Earlier attempts produced internal reasoning ...", or "That is
a second reply in a row ..." about a message the model had not seen yet) and, with the reminders
already counted as spent, got a single attempt before the turn ended "after all retries".
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

_REASONING = {"role": "assistant", "content": None, "reasoning_content": "Let me think again."}
_CORRECTION = "Actually, just say HELLO."
_HINTS = ("Do not keep thinking", "second reply in a row", "Earlier attempts produced internal reasoning")


@pytest.mark.parametrize("redirect_on", [3, 4], ids=["during-the-second-reminder", "during-the-capped-retry"])
@pytest.mark.parametrize("ordinary_empty", [False, True], ids=["reasoning", "empty"])
def test_a_correction_mid_ladder_gets_its_own_retries(tmp_path, monkeypatch, redirect_on, ordinary_empty):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model:\n  supports_vision: true\n  context_length: 128000\n"
        "auxiliary:\n  title_generation:\n    enabled: false\n"
    )
    from run_agent import AIAgent
    import agent.turn_empty_response as recovery

    monkeypatch.setattr(recovery, "interruptible_backoff_sleep", lambda *a, **kw: None)
    sent, holder = [], {}

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sent.append(payload)
            if len(sent) == redirect_on:
                # The user redirects while this request is in flight; hold the reply until the
                # client drops the cancelled request (EOF on the socket).
                holder["agent"].redirect(_CORRECTION)
                self.connection.settimeout(20)
                try:
                    self.rfile.read(1)
                except OSError:
                    pass
            empty = ordinary_empty and _CORRECTION in json.dumps(payload["messages"])
            message = {"role": "assistant", "content": ""} if empty else _REASONING
            body = json.dumps({
                "id": "x", "model": "test-model", "created": 0,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop" if empty else "tool_calls"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass  # the redirect cancelled this request

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        agent = None
        try:
            agent = AIAgent(
                model="test-model", provider="custom", api_key="test-key",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
                skip_memory=True, save_trajectories=False,
            )
            agent._disable_streaming = True
            agent._use_prompt_caching = False
            agent.compression_enabled = False
            agent.tool_delay = 0
            holder["agent"] = agent
            agent.run_conversation("Answer briefly.")
        finally:
            if agent is not None:
                agent.client.close()
            server.shutdown()
            thread.join(timeout=5)

    after = [p for p in sent if _CORRECTION in json.dumps(p["messages"])]
    assert after, "precondition: the redirect was applied and the correction went out"
    first_tail = json.dumps(after[0]["messages"][-1])
    assert not [h for h in _HINTS if h in first_tail], "the correction went out carrying the replaced request's hint"
    assert all(p.get("reasoning_effort") == sent[0].get("reasoning_effort") for p in sent)
    # Both cases get four requests: the original plus three ordinary retries, or the
    # original plus two completion reminders and one capped retry.
    assert len(after) == 4, f"the correction got {len(after)} attempt(s)"
    if not ordinary_empty:
        tails = [json.dumps(p["messages"][-1]) for p in after]
        assert _HINTS[0] in tails[1] and _HINTS[1] in tails[2] and _HINTS[2] in tails[3]
