"""fetch_models() must decode compressed /models responses (issue #156423).

The Kimi Coding profile ships ``Accept-Encoding: gzip`` in ``default_headers``,
so ``api.kimi.com/coding/v1/models`` answers with a gzipped body. Reading it
straight into ``json.loads(...decode())`` raised on the gzip magic bytes; the
exception is swallowed by design (the caller falls back to the curated
catalog), so the failure was invisible and newly released models simply never
showed up in the picker.
"""

import gzip
import json
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from providers import get_provider_profile
from providers.base import ProviderProfile


class _EncodedModelHandler(BaseHTTPRequestHandler):
    """Serves /models with a body compressed using the given encoding."""

    encoding = "gzip"
    omit_encoding = False
    plain_body = False
    models = [{"id": "k3.1-pro"}, {"id": "k3-256k"}]
    seen_paths: list[str] = []
    seen_accept_encoding: list[str | None] = []

    def do_GET(self):
        type(self).seen_paths.append(self.path)
        type(self).seen_accept_encoding.append(self.headers.get("Accept-Encoding"))
        if self.path.rstrip("/") != "/models":
            self.send_response(404)
            self.end_headers()
            return
        raw = json.dumps({"data": self.models}).encode()
        if self.plain_body:
            body = raw
        elif self.encoding in ("gzip", "x-gzip"):
            body = gzip.compress(raw)
        elif self.encoding == "deflate":
            body = zlib.compress(raw)
        else:
            body = raw
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if not self.omit_encoding:
            self.send_header("Content-Encoding", self.encoding)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass  # suppress noise


def _start_server(encoding, models=None, *, omit_encoding=False, plain_body=False):
    handler = type(
        "_Handler",
        (_EncodedModelHandler,),
        {
            "encoding": encoding,
            "models": models or _EncodedModelHandler.models,
            "omit_encoding": omit_encoding,
            "plain_body": plain_body,
            "seen_paths": [],
            "seen_accept_encoding": [],
        },
    )
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _fetch(encoding, models=None, *, omit_encoding=False, plain_body=False):
    server, port = _start_server(encoding, models, omit_encoding=omit_encoding, plain_body=plain_body)
    try:
        profile = ProviderProfile(name="test", base_url=f"http://127.0.0.1:{port}")
        return profile.fetch_models(base_url=f"http://127.0.0.1:{port}")
    finally:
        server.shutdown()
        server.server_close()


class TestFetchModelsCompressedResponse:
    @pytest.mark.parametrize("encoding", ["gzip", "x-gzip"])
    def test_gzip_body_is_decompressed(self, encoding):
        """A gzipped catalog must be parsed, not silently dropped to None."""
        assert _fetch(encoding) == ["k3.1-pro", "k3-256k"]

    def test_deflate_body_is_decompressed(self):
        assert _fetch("deflate") == ["k3.1-pro", "k3-256k"]

    def test_identity_body_still_parses(self):
        """Uncompressed responses keep working (no Content-Encoding header path)."""
        server, port = _start_server("identity")
        try:
            profile = ProviderProfile(name="test", base_url=f"http://127.0.0.1:{port}")
            # No Content-Encoding at all: the handler still sets "identity", which must be a no-op.
            assert profile.fetch_models(base_url=f"http://127.0.0.1:{port}") == ["k3.1-pro", "k3-256k"]
        finally:
            server.shutdown()
            server.server_close()

    def test_gzip_body_without_header_is_detected(self):
        """An intermediary may forward gzip bytes with no Content-Encoding.

        The gzip magic number is the only signal left, so decoding must fall back to it
        instead of handing the compressed bytes to UTF-8.
        """
        assert _fetch("gzip", omit_encoding=True) == ["k3.1-pro", "k3-256k"]

    @pytest.mark.parametrize("encoding", ["gzip", "x-gzip"])
    def test_plain_json_mislabelled_as_gzip_still_parses(self, encoding):
        """A server may label an uncompressed JSON body as gzip.

        The header alone must not send plain JSON into ``gzip.decompress``; the magic
        number decides, so a mislabelled body is parsed as-is.
        """
        assert _fetch(encoding, plain_body=True) == ["k3.1-pro", "k3-256k"]


class TestKimiProfileCatalogPath:
    """Drive the decode through the registered Kimi profile, the caller that triggers it.

    ``KimiProfile`` ships ``Accept-Encoding: gzip`` in its ``default_headers``, so the
    profile path is what actually makes a provider answer with a compressed catalog; a
    bare ``ProviderProfile`` never sends that header. Pin the profile path end to end:
    the request must advertise gzip, the compressed catalog must come back as live ids,
    and the coding-only ``k3`` slug must stay off a non-coding endpoint.
    """

    def test_registered_profile_advertises_gzip_and_decodes_its_catalog(self):
        profile = get_provider_profile("kimi-coding")
        assert profile is not None, "kimi-coding profile must be registered"
        server, port = _start_server(
            "gzip",
            [{"id": "k3"}, {"id": "k3.1-pro"}, {"id": "k3-256k"}, {"id": "k3.2-flash"}],
        )
        try:
            models = profile.fetch_models(api_key="sk-test", base_url=f"http://127.0.0.1:{port}")
            handler = server.RequestHandlerClass
        finally:
            server.shutdown()
            server.server_close()

        assert models == ["k3.1-pro", "k3-256k", "k3.2-flash"]
        assert handler.seen_accept_encoding == ["gzip"]
