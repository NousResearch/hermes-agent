"""Exercise the actual OpenAI SSE decoder over a local HTTP/1.1 connection."""
import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from agent.chat_completion_helpers import _StreamingCall


@pytest.mark.parametrize("ending", ["normal", "gzip", "stalled", "truncated"])
def test_completion_keeps_socket_only_after_http_eof(ending):
    ports = []
    release = threading.Event()
    stalled = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            ports.append(self.client_address[1])
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            chunks = [b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\ndata: [DO', b'NE]\n\n']
            if ending == "gzip":
                self.send_header("Content-Encoding", "gzip")
                chunks = [gzip.compress(b"".join(chunks))]
            self.end_headers()
            for data in chunks:
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            if ending == "stalled":
                if not release.wait(3):
                    stalled.set()
                self.close_connection = True
            elif ending == "truncated":
                self.close_connection = True
            else:
                self.wfile.write(b"0\r\n\r\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            with openai.OpenAI(base_url=url, api_key="test", max_retries=0, timeout=5,
                               http_client=httpx.Client(trust_env=False)) as client:
                for _ in range(2):
                    with client.chat.completions.create(model="test", messages=[], stream=True) as stream:
                        _StreamingCall._chat_stream_created(MagicMock(), stream)
                        assert [chunk.choices[0].delta.content for chunk in stream] == ["ok"]
                    assert not stalled.is_set()
            assert len(ports) == 2
            assert (ports[0] == ports[1]) == (ending in {"normal", "gzip"})
        finally:
            release.set()
            server.shutdown()
            thread.join()
