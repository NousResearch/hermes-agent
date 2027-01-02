"""fetch_models() must decode Content-Encoding: gzip / deflate bodies.

urllib does not transparently decompress, so a provider that answers the
/models probe with a compressed body (Kimi Code advertises
``Accept-Encoding: gzip`` in its default_headers) used to make the whole
probe fail and silently dropped the provider back to its static floor.
"""

import gzip
import json
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from providers.base import ProviderProfile


class _CompressedModelHandler(BaseHTTPRequestHandler):
    """Serves /models with a configurable Content-Encoding."""

    encoding = "gzip"
    models = [{"id": "compressed-model-1"}, {"id": "compressed-model-2"}]

    def do_GET(self):
        if self.path.rstrip("/") != "/models":
            self.send_response(404)
            self.end_headers()
            return
        raw = json.dumps({"data": self.models}).encode()
        if self.encoding == "gzip":
            body = gzip.compress(raw)
        elif self.encoding == "deflate":
            body = zlib.compress(raw)
        else:
            body = raw
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if self.encoding:
            self.send_header("Content-Encoding", self.encoding)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass  # suppress noise


def _start_server(encoding):
    _CompressedModelHandler.encoding = encoding
    server = HTTPServer(("127.0.0.1", 0), _CompressedModelHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _fetch(port):
    profile = ProviderProfile(
        name="test",
        base_url="http://127.0.0.1:1",
        models_url=f"http://127.0.0.1:{port}/models",
    )
    return profile.fetch_models(api_key="test-key", base_url=f"http://127.0.0.1:{port}")


class TestFetchModelsContentEncoding:
    def test_gzip_body_is_decoded(self):
        server, port = _start_server("gzip")
        try:
            assert _fetch(port) == ["compressed-model-1", "compressed-model-2"]
        finally:
            server.shutdown()

    def test_deflate_body_is_decoded(self):
        server, port = _start_server("deflate")
        try:
            assert _fetch(port) == ["compressed-model-1", "compressed-model-2"]
        finally:
            server.shutdown()

    def test_identity_body_still_works(self):
        """The no-encoding path must be untouched by the new decode branch."""
        server, port = _start_server("")
        try:
            assert _fetch(port) == ["compressed-model-1", "compressed-model-2"]
        finally:
            server.shutdown()
