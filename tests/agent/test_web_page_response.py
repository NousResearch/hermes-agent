"""A base URL that serves a web page: a few tries, then copy that says to check the address."""

import gzip
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.error_classifier import classify_api_error
from agent.served_model import install_llm_response_hook
from agent.turn_failure_copy import nonretryable_copy
from run_agent import AIAgent

_PAGE = b"<!doctype html><html><head><title>Open WebUI</title></head><body>app</body></html>"
_BASE = "http://user:s3cret@box.example:3000/9f8e7d6c5b4a/?key=abc"


def _call(status, body, *, stream, headers=None):
    """What the chat wire gets from a server giving this answer: the reply text, or the raised error."""
    reply = httpx.Response(status, headers={"content-type": "text/html; charset=utf-8", **(headers or {})}, stream=httpx.ByteStream(body))
    http = httpx.Client(transport=httpx.MockTransport(lambda request: reply))
    client = install_llm_response_hook(OpenAI(
        api_key="k", base_url="http://box.example:3000/9f8e7d6c5b4a", max_retries=0, http_client=http))
    try:
        answer = client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=stream)
        return "".join(c.choices[0].delta.content or "" for c in answer) if stream else answer
    except Exception as exc:
        return exc


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("status,body,headers", [
    (200, _PAGE, None), (200, gzip.compress(_PAGE), {"content-encoding": "gzip"}), (404, _PAGE, None)])
def test_web_page_names_the_address_without_credentials(stream, status, body, headers):
    error = _call(status, body, stream=stream, headers=headers)
    assert isinstance(error, Exception)
    verdict = classify_api_error(error, provider="custom", model="m", base_url=_BASE)
    assert (verdict.retryable, verdict.should_fallback) == (True, True)
    copy = nonretryable_copy(verdict, provider="custom", model="m", summary="", agent=SimpleNamespace())
    assert "http://box.example:3000 returned a web page" in copy and "base URL" in copy
    for text in (copy, AIAgent._summarize_api_error(error), str(error) if status == 200 else ""):
        assert not [part for part in ("s3cret", "abc", "9f8e7d6c5b4a", "/chat/completions") if part in text]


def test_many_leading_comments_do_not_stall_page_detection():
    code = ("from agent.web_page_response import _is_page; c = '<!-- a -->\\n' * 1000; "
            "print(_is_page(c + '<div>x</div>'), _is_page(c + '<!doctype html>'))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True)
    assert done.stdout.split() == ["False", "True"]


@pytest.mark.parametrize("status", [200, 404])
@pytest.mark.parametrize("pages,requests,answer", [(1, 2, "ONLINE"), (99, 3, "returned a web page")])
def test_turn_outlasts_a_temporary_page_and_stops_at_a_permanent_one(status, pages, requests, answer):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            if not self.path.endswith("/chat/completions"):  # a server-kind probe
                return self.send_error(404)
            seen.append(self.path)
            page = len(seen) <= pages
            chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ONLINE"}, "finish_reason": "stop"}]}
            self.send_response(status if page else 200)
            self.send_header("content-type", "text/html" if page else "text/event-stream")
            self.end_headers()
            self.wfile.write(_PAGE if page else f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        agent = AIAgent(base_url=f"http://127.0.0.1:{server.server_port}", api_key="k", provider="custom", model="m",
                        api_mode="chat_completions", enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
                        skip_memory=True, stream_delta_callback=lambda text: None)
        result = agent.run_conversation("hi")
    finally:
        server.shutdown()
        server.server_close()
    assert (len(seen), answer in result["final_response"]) == (requests, True)


def test_proxy_error_page_and_mislabelled_stream_keep_working():
    outage = classify_api_error(_call(502, _PAGE, stream=True), provider="custom", model="m", base_url=_BASE)
    assert (outage.reason.value, outage.retryable) == ("server_error", True)
    chunk = b'data: {"id":"x","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"<html> ok"}}]}\n\n'
    assert _call(200, chunk + b"data: [DONE]\n\n", stream=True) == "<html> ok"
