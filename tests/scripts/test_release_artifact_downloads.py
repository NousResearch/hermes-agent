"""Retry, truncation, and read-back verification for release_artifacts HTTPS downloads."""
from __future__ import annotations

import datetime
import email.message
import hashlib
import http.client
import io
import ipaddress
import os
import ssl
import stat
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.bundles import release_artifacts as artifacts
from scripts.bundles.release_artifacts import materialize

SMOKE_RESULTS = {
    name: {'result': 'success'}
    for name in ('smoke-darwin-arm64', 'smoke-win32-arm64', 'smoke-win32-x64')
}
RELEASE_EPOCH = 1_787_965_323


def _single_file_manifest(
    public_base: str,
    payload: bytes,
    *,
    filename: str = 'HermesBundled-1.2.3-win-x64.msixbundle',
    include_size: bool = True,
) -> dict:
    tag, archive, commit = 'v1.2.3', 'rc.2-v1.2.3', 'a' * 40
    item: dict = {
        'path': filename,
        'sha256': hashlib.sha256(payload).hexdigest(),
        'url': f'{public_base.rstrip("/")}/releases/tag/{archive}/{filename}',
    }
    if include_size:
        item['size'] = len(payload)
    return {
        'schema': 2,
        'tag': tag,
        'archive': archive,
        'commit': commit,
        'releaseEpoch': RELEASE_EPOCH,
        'packages': [],
        'files': [item],
        'smoke_results': {name: {'result': 'skipped'} for name in SMOKE_RESULTS},
    }


class _FakeResponse:
    def __init__(
        self,
        url: str,
        chunks: list[bytes | Exception],
        headers: dict[str, str] | None = None,
        *,
        status: int = 200,
        chunked: bool = False,
    ):
        self._url = url
        self._chunks = list(chunks)
        self.headers = dict(headers) if headers is not None else {}
        self.code = status
        self.msg = 'OK' if status == 200 else 'Redirect'
        self.chunked = chunked
        self.reads = 0
        self.closed = False

    def geturl(self) -> str:
        return self._url

    def info(self) -> dict[str, str]:
        return self.headers

    def read(self, size: int = -1) -> bytes:
        self.reads += 1
        if size == -1:
            collected = bytearray()
            while self._chunks:
                item = self._chunks.pop(0)
                if isinstance(item, Exception):
                    raise item
                collected.extend(item)
            return bytes(collected)
        if not self._chunks:
            return b''
        item = self._chunks.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def _patch_https_transport(monkeypatch, handler) -> None:
    monkeypatch.setattr(urllib.request, '_opener', None)
    monkeypatch.setattr(urllib.request.HTTPSHandler, 'https_open', lambda _self, req: handler(req, req.timeout))


def _http_error(url: str, code: int, msg: str, body: bytes = b'') -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, msg, hdrs=email.message.Message(), fp=io.BytesIO(body))


def _write_self_signed_cert(tmp_path: Path, prefix: str) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'localhost')])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC))
        .not_valid_after(datetime.datetime(2099, 1, 1, tzinfo=datetime.UTC))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName('localhost'),
                x509.IPAddress(ipaddress.ip_address('127.0.0.1')),
            ]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = tmp_path / f'{prefix}-cert.pem', tmp_path / f'{prefix}-key.pem'
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return cert_file, key_file


def _run_truncating_tls_server(tmp_path: Path, payload: bytes, truncate_attempts: int):
    cert_file, key_file = _write_self_signed_cert(tmp_path, 'tls')
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            if len(requests) <= truncate_attempts:
                self.wfile.write(payload[: len(payload) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert_file, key_file)
    server.socket = server_ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, cert_file, requests


def test_materialize_retries_real_tls_premature_eof_and_verifies_payload(tmp_path, monkeypatch):
    payload = b'release-bundle-payload-' * 256
    server, thread, cert_file, requests = _run_truncating_tls_server(tmp_path, payload, truncate_attempts=2)
    try:
        base = f'https://127.0.0.1:{server.server_port}'
        manifest = _single_file_manifest(base, payload)
        sleeps: list[float] = []
        monkeypatch.setenv('SSL_CERT_FILE', str(cert_file))
        monkeypatch.setattr(urllib.request, '_opener', None)
        monkeypatch.setattr(time, 'sleep', sleeps.append)

        out = tmp_path / 'out'
        materialize(manifest, out, public_base=base)

        target = out / manifest['files'][0]['path']
        assert target.read_bytes() == payload
        assert [p.name for p in out.iterdir()] == [target.name]
        assert len(requests) == 3
        assert sleeps == [1.0, 2.0]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_materialize_retries_chunked_truncated_stream_without_content_length(tmp_path, monkeypatch):
    base = 'https://assets.example'
    payload = b'chunked-bundle-bytes-' * 64
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    calls: list[float | None] = []
    sleeps: list[float] = []

    def fake_urlopen(req, timeout=None):
        calls.append(timeout)
        if len(calls) < 3:
            return _FakeResponse(url, [payload[: len(payload) // 2]], headers={})
        return _FakeResponse(url, [payload[:300], payload[300:]], headers={})

    _patch_https_transport(monkeypatch, fake_urlopen)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'out'
    materialize(manifest, out, public_base=base)

    target = out / manifest['files'][0]['path']
    assert target.read_bytes() == payload
    assert [p.name for p in out.iterdir()] == [target.name]
    assert len(calls) == 3
    assert all(timeout is not None and timeout <= 60 for timeout in calls)
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize('failure_kind', ['timeout', 'incomplete_read', 'url_error', 'http_524'])
def test_materialize_retries_transient_transport_errors(tmp_path, monkeypatch, failure_kind):
    base = 'https://assets.example'
    payload = b'transient-retry-payload-' * 32
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    calls: list[float | None] = []
    sleeps: list[float] = []
    closed_errors: list[urllib.error.HTTPError] = []

    def fake_urlopen(req, timeout=None):
        calls.append(timeout)
        if len(calls) < 3:
            if failure_kind == 'timeout':
                return _FakeResponse(url, [payload[:64], TimeoutError('read timed out')],
                                     headers={'Content-Length': str(len(payload))})
            if failure_kind == 'incomplete_read':
                return _FakeResponse(url, [payload[:64], http.client.IncompleteRead(payload[:64], len(payload) - 64)],
                                     headers={'Content-Length': str(len(payload))})
            if failure_kind == 'url_error':
                raise urllib.error.URLError('connection reset')
            err = _http_error(url, 524, 'A Timeout Occurred', b'edge timeout')
            closed_errors.append(err)
            raise err
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    _patch_https_transport(monkeypatch, fake_urlopen)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'out'
    materialize(manifest, out, public_base=base)

    target = out / manifest['files'][0]['path']
    assert target.read_bytes() == payload
    assert [p.name for p in out.iterdir()] == [target.name]
    assert len(calls) == 3
    assert all(timeout is not None and timeout <= 60 for timeout in calls)
    assert sleeps == [1.0, 2.0]
    assert all(err.fp is None or err.fp.closed for err in closed_errors)


def test_materialize_fails_loudly_on_persistent_digest_mismatch_without_corrupt_file(tmp_path, monkeypatch):
    base = 'https://assets.example'
    expected = b'expected-release-bytes' * 16
    wrong = b'tampered-release-bytes' * 16
    assert len(wrong) == len(expected)
    manifest = _single_file_manifest(base, expected)
    url = manifest['files'][0]['url']
    calls = []
    sleeps: list[float] = []

    def fake_urlopen(req, timeout=None):
        calls.append(timeout)
        return _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))})

    _patch_https_transport(monkeypatch, fake_urlopen)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='Artifact digest mismatch') as exc_info:
        materialize(manifest, out, public_base=base)

    message = str(exc_info.value)
    assert f'{len(wrong)}/{len(expected)} bytes' in message
    assert hashlib.sha256(wrong).hexdigest() in message
    assert hashlib.sha256(expected).hexdigest() in message
    assert len(calls) == 2
    assert sleeps == [1.0]
    assert not (out / manifest['files'][0]['path']).exists()
    assert list(out.iterdir()) == []


def test_materialize_aborts_oversized_stream_and_cleans_up(tmp_path, monkeypatch):
    base = 'https://assets.example'
    expected = b'small-payload'
    manifest = _single_file_manifest(base, expected)
    url = manifest['files'][0]['url']
    responses: list[_FakeResponse] = []
    sleeps: list[float] = []

    def chunked_oversize(req, timeout=None):
        resp = _FakeResponse(url, [b'a' * 10, b'b' * 10, b'c' * 10, b'd' * 10], headers={})
        responses.append(resp)
        return resp

    _patch_https_transport(monkeypatch, chunked_oversize)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'chunked-over'
    with pytest.raises(ValueError, match='Artifact digest mismatch') as exc_info:
        materialize(manifest, out, public_base=base)
    assert str(len(expected)) in str(exc_info.value)
    assert len(responses) == 2 and sleeps == [1.0]
    assert all(resp.reads == 2 for resp in responses)
    assert list(out.iterdir()) == []

    header_responses: list[_FakeResponse] = []
    sleeps.clear()

    def header_oversize(req, timeout=None):
        resp = _FakeResponse(url, [b'x' * 100], headers={'Content-Length': '100'})
        header_responses.append(resp)
        return resp

    _patch_https_transport(monkeypatch, header_oversize)
    out2 = tmp_path / 'header-over'
    with pytest.raises(ValueError, match='Artifact digest mismatch'):
        materialize(manifest, out2, public_base=base)
    assert len(header_responses) == 2
    assert all(resp.reads == 0 for resp in header_responses)
    assert list(out2.iterdir()) == []


def test_materialize_fails_fast_on_non_https_404_tls_and_disk_error(tmp_path, monkeypatch):
    base = 'https://assets.example'
    payload = b'fail-fast-payload'
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    calls = 0

    def redirect_http(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResponse('http://downgraded.example/file', [payload], headers={'Content-Length': str(len(payload))})

    _patch_https_transport(monkeypatch, redirect_http)
    out_http = tmp_path / 'http-redirect'
    with pytest.raises(ValueError, match='redirected outside HTTPS'):
        materialize(manifest, out_http, public_base=base)
    assert calls == 1 and sleeps == []
    assert not (out_http / manifest['files'][0]['path']).exists()
    assert list(out_http.iterdir()) == []

    calls = 0

    def not_found(req, timeout=None):
        nonlocal calls
        calls += 1
        raise _http_error(url, 404, 'Not Found')

    _patch_https_transport(monkeypatch, not_found)
    with pytest.raises(urllib.error.HTTPError) as http_err:
        materialize(manifest, tmp_path / 'not-found', public_base=base)
    assert http_err.value.code == 404 and calls == 1 and sleeps == []

    calls = 0

    def bad_tls(req, timeout=None):
        nonlocal calls
        calls += 1
        raise urllib.error.URLError(ssl.SSLCertVerificationError('certificate verify failed'))

    _patch_https_transport(monkeypatch, bad_tls)
    with pytest.raises(urllib.error.URLError):
        materialize(manifest, tmp_path / 'bad-tls', public_base=base)
    assert calls == 1 and sleeps == []

    calls = 0

    def good_response(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    _patch_https_transport(monkeypatch, good_response)
    out_disk = tmp_path / 'disk-error'
    (out_disk / manifest['files'][0]['path']).mkdir(parents=True)
    with pytest.raises(OSError):
        materialize(manifest, out_disk, public_base=base)
    assert calls == 1 and sleeps == []
    assert [p.name for p in out_disk.iterdir()] == [manifest['files'][0]['path']]


def test_materialize_tracks_transport_and_complete_mismatch_budgets_together(tmp_path, monkeypatch):
    base = 'https://assets.example'
    expected = b'mixed-budget-payload-bytes'
    wrong = b'WRONG-budget-payload-bytes'
    manifest = _single_file_manifest(base, expected)
    url = manifest['files'][0]['url']
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    sequence = [
        _FakeResponse(url, [expected[:8], TimeoutError('stalled')], headers={'Content-Length': str(len(expected))}),
        _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))}),
        _FakeResponse(url, [expected[:10]], headers={'Content-Length': str(len(expected))}),
        _FakeResponse(url, [expected], headers={'Content-Length': str(len(expected))}),
    ]
    calls = 0

    def mixed_recover(req, timeout=None):
        nonlocal calls
        resp = sequence[calls]
        calls += 1
        return resp

    _patch_https_transport(monkeypatch, mixed_recover)
    out_ok = tmp_path / 'mixed-ok'
    materialize(manifest, out_ok, public_base=base)
    assert (out_ok / manifest['files'][0]['path']).read_bytes() == expected
    assert calls == 4 and sleeps == [1.0, 2.0, 4.0]

    sleeps.clear()
    calls = 0
    sequence_fail = [
        _FakeResponse(url, [expected[:8], TimeoutError('stalled')], headers={'Content-Length': str(len(expected))}),
        _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))}),
        _FakeResponse(url, [wrong], headers={'Content-Length': str(len(wrong))}),
        _FakeResponse(url, [expected], headers={'Content-Length': str(len(expected))}),
    ]

    def mixed_fail(req, timeout=None):
        nonlocal calls
        resp = sequence_fail[calls]
        calls += 1
        return resp

    _patch_https_transport(monkeypatch, mixed_fail)
    out_fail = tmp_path / 'mixed-fail'
    with pytest.raises(ValueError, match='Artifact digest mismatch'):
        materialize(manifest, out_fail, public_base=base)
    assert calls == 3 and sleeps == [1.0, 2.0]
    assert list(out_fail.iterdir()) == []


def test_public_readback_helpers_retry_transient_errors_and_fail_fast_on_mismatch(tmp_path, monkeypatch):
    from scripts.releases import r2

    base = 'https://assets.example'
    key = 'releases/win32/stable/stable.appinstaller'
    url = f'{base}/{key}'
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    head_calls = 0

    def flaky_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        if head_calls == 1:
            raise TimeoutError('head timeout')
        if head_calls == 2:
            raise _http_error(url, 503, 'Unavailable')
        return _FakeResponse(url, [], headers={'Content-Length': '128'})

    _patch_https_transport(monkeypatch, flaky_head)
    artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    head_calls = 0

    def stale_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        return _FakeResponse(url, [], headers={'Content-Length': '64'})

    _patch_https_transport(monkeypatch, stale_head)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 1 and sleeps == []

    sleeps.clear()
    bytes_calls = 0
    expected_page = b'<html>release</html>'

    def flaky_bytes(req, timeout=None):
        nonlocal bytes_calls
        bytes_calls += 1
        if bytes_calls == 1:
            return _FakeResponse(url, [http.client.IncompleteRead(b'<html>', 14)],
                                 headers={'Content-Length': str(len(expected_page))})
        if bytes_calls == 2:
            raise _http_error(url, 502, 'Bad Gateway')
        return _FakeResponse(url, [expected_page], headers={'Content-Length': str(len(expected_page))})

    _patch_https_transport(monkeypatch, flaky_bytes)
    artifacts._verify_public_bytes(base, key, expected_page)
    assert bytes_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    bytes_calls = 0

    def wrong_bytes(req, timeout=None):
        nonlocal bytes_calls
        bytes_calls += 1
        return _FakeResponse(url, [b'<html>stale!!</html>'], headers={'Content-Length': '20'})

    _patch_https_transport(monkeypatch, wrong_bytes)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        artifacts._verify_public_bytes(base, key, expected_page)
    assert bytes_calls == 1 and sleeps == []

    sleeps.clear()
    pointer_file = tmp_path / 'stable.appinstaller'
    pointer_body = b'<AppInstaller Version="1.2.3.0"/>'
    pointer_file.write_bytes(pointer_body)
    uploads: list[str] = []
    monkeypatch.setattr(r2, 'put', lambda **kw: uploads.append(kw['key']))
    pointer_calls = 0

    def flaky_pointer(req, timeout=None):
        nonlocal pointer_calls
        pointer_calls += 1
        if pointer_calls == 1:
            return _FakeResponse(url, [pointer_body[:10], TimeoutError('stalled')],
                                 headers={'Content-Length': str(len(pointer_body))})
        if pointer_calls == 2:
            return _FakeResponse(url, [pointer_body[:10]], headers={'Content-Length': str(len(pointer_body))})
        return _FakeResponse(url, [pointer_body], headers={'Content-Length': str(len(pointer_body))})

    _patch_https_transport(monkeypatch, flaky_pointer)
    publish_pointer = artifacts._pointer_publisher('v1.2.3', base)
    publish_pointer(key, pointer_file)
    assert uploads == [key]
    assert pointer_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    pointer_calls = 0

    def mismatch_pointer(req, timeout=None):
        nonlocal pointer_calls
        pointer_calls += 1
        bad = b'X' * len(pointer_body)
        return _FakeResponse(url, [bad], headers={'Content-Length': str(len(bad))})

    _patch_https_transport(monkeypatch, mismatch_pointer)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        publish_pointer(key, pointer_file, upload=False)
    assert pointer_calls == 1 and sleeps == []

    sleeps.clear()
    pointer_calls = 0

    def redirected_pointer(req, timeout=None):
        nonlocal pointer_calls
        pointer_calls += 1
        return _FakeResponse('http://downgraded.example/' + key, [pointer_body],
                             headers={'Content-Length': str(len(pointer_body))})

    _patch_https_transport(monkeypatch, redirected_pointer)
    with pytest.raises(ValueError, match='redirected outside HTTPS'):
        publish_pointer(key, pointer_file, upload=False)
    assert pointer_calls == 1 and sleeps == []

    sleeps.clear()
    head_calls = 0

    def always_timeout_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        raise TimeoutError('head stalled')

    _patch_https_transport(monkeypatch, always_timeout_head)
    with pytest.raises(TimeoutError, match='head stalled'):
        artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 4 and sleeps == [1.0, 2.0, 4.0]

    sleeps.clear()
    head_calls = 0

    def not_found_readback(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        raise _http_error(url, 404, 'Not Found')

    _patch_https_transport(monkeypatch, not_found_readback)
    with pytest.raises(urllib.error.HTTPError):
        artifacts._verify_public_bytes(base, key, expected_page)
    assert head_calls == 1 and sleeps == []


def test_materialize_exhaustion_and_sizeless_receipt_handling(tmp_path, monkeypatch):
    base = 'https://assets.example'
    payload = b'exhaustion-check-payload-' * 16
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    timeout_calls = 0

    def always_timeout(req, timeout=None):
        nonlocal timeout_calls
        timeout_calls += 1
        return _FakeResponse(url, [payload[:32], TimeoutError('socket stalled')],
                             headers={'Content-Length': str(len(payload))})

    _patch_https_transport(monkeypatch, always_timeout)
    out_timeout = tmp_path / 'timeout-exhausted'
    with pytest.raises(TimeoutError, match='socket stalled'):
        materialize(manifest, out_timeout, public_base=base)
    assert timeout_calls == 4 and sleeps == [1.0, 2.0, 4.0]
    assert list(out_timeout.iterdir()) == []

    sleeps.clear()
    trunc_calls = 0
    short = payload[:100]

    def always_truncated(req, timeout=None):
        nonlocal trunc_calls
        trunc_calls += 1
        return _FakeResponse(url, [short], headers={'Content-Length': str(len(payload))})

    _patch_https_transport(monkeypatch, always_truncated)
    out_trunc = tmp_path / 'trunc-exhausted'
    with pytest.raises(ValueError, match='Artifact digest mismatch') as exc_info:
        materialize(manifest, out_trunc, public_base=base)
    msg = str(exc_info.value)
    assert f'truncated: got {len(short)}/{len(payload)} bytes, Content-Length {len(payload)}' in msg
    assert hashlib.sha256(short).hexdigest() in msg
    assert hashlib.sha256(payload).hexdigest() in msg
    assert trunc_calls == 4 and sleeps == [1.0, 2.0, 4.0]
    assert list(out_trunc.iterdir()) == []

    sleeps.clear()
    sizeless = _single_file_manifest(base, payload, include_size=False)
    sizeless_calls = 0

    def sizeless_trunc_then_ok(req, timeout=None):
        nonlocal sizeless_calls
        sizeless_calls += 1
        if sizeless_calls == 1:
            return _FakeResponse(url, [short], headers={'Content-Length': str(len(payload))})
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    _patch_https_transport(monkeypatch, sizeless_trunc_then_ok)
    out_sizeless = tmp_path / 'sizeless-ok'
    materialize(sizeless, out_sizeless, public_base=base)
    assert (out_sizeless / sizeless['files'][0]['path']).read_bytes() == payload
    assert sizeless_calls == 2 and sleeps == [1.0]


def _run_https_to_http_redirect_servers(tmp_path: Path, payload: bytes, *, http_status: int):
    cert_file, key_file = _write_self_signed_cert(tmp_path, 'redir')
    http_hits: list[tuple[str, str]] = []
    https_port_holder = [0]

    class HttpHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str):
            http_hits.append((method, self.path))
            if http_status == 302:
                self.send_response(302)
                self.send_header('Location', f'https://127.0.0.1:{https_port_holder[0]}/final')
                self.end_headers()
                return
            self.send_response(http_status)
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            self._handle('GET')

        def do_HEAD(self):
            self._handle('HEAD')

        def log_message(self, format: str, *args: object) -> None:
            pass

    http_server = ThreadingHTTPServer(('127.0.0.1', 0), HttpHandler)
    http_thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    http_thread.start()

    class HttpsHandler(BaseHTTPRequestHandler):
        def _handle(self, include_body: bool):
            if self.path == '/final':
                self.send_response(200)
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                if include_body:
                    self.wfile.write(payload)
                return
            self.send_response(302)
            self.send_header('Location', f'http://127.0.0.1:{http_server.server_port}/hop')
            self.end_headers()

        def do_GET(self):
            self._handle(include_body=True)

        def do_HEAD(self):
            self._handle(include_body=False)

        def log_message(self, format: str, *args: object) -> None:
            pass

    https_server = ThreadingHTTPServer(('127.0.0.1', 0), HttpsHandler)
    https_port_holder[0] = https_server.server_port
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert_file, key_file)
    https_server.socket = server_ctx.wrap_socket(https_server.socket, server_side=True)
    https_thread = threading.Thread(target=https_server.serve_forever, daemon=True)
    https_thread.start()
    return https_server, https_thread, http_server, http_thread, cert_file, http_hits


@pytest.mark.parametrize('http_status', [302, 503])
def test_https_to_http_redirect_is_rejected_before_contacting_http_endpoint(tmp_path, monkeypatch, http_status):
    payload = b'downgrade-chain-payload'
    https_srv, https_thr, http_srv, http_thr, cert_file, http_hits = _run_https_to_http_redirect_servers(
        tmp_path, payload, http_status=http_status,
    )
    try:
        base = f'https://127.0.0.1:{https_srv.server_port}'
        manifest = _single_file_manifest(base, payload)
        sleeps: list[float] = []
        monkeypatch.setenv('SSL_CERT_FILE', str(cert_file))
        monkeypatch.setattr(urllib.request, '_opener', None)
        monkeypatch.setattr(time, 'sleep', sleeps.append)

        out = tmp_path / 'out'
        with pytest.raises(ValueError, match='redirected outside HTTPS'):
            materialize(manifest, out, public_base=base)
        assert http_hits == [] and sleeps == []
        assert list(out.iterdir()) == []

        key = 'releases/win32/stable/stable.appinstaller'
        with pytest.raises(ValueError, match='redirected outside HTTPS'):
            artifacts._verify_public_head_size(base, key, len(payload))
        with pytest.raises(ValueError, match='redirected outside HTTPS'):
            artifacts._verify_public_bytes(base, key, payload)
        pointer_file = tmp_path / 'stable.appinstaller'
        pointer_file.write_bytes(payload)
        publish_pointer = artifacts._pointer_publisher('v1.2.3', base)
        with pytest.raises(ValueError, match='redirected outside HTTPS'):
            publish_pointer(key, pointer_file, upload=False)
        assert http_hits == [] and sleeps == []
        # Even if a caller replaces urllib.request.urlopen with an unguarded opener,
        # the guarded redirect handler stays active across all four readers.
        unguarded_ctx = ssl.create_default_context(cafile=str(cert_file))
        unguarded_opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=unguarded_ctx),
        ).open
        monkeypatch.setattr(urllib.request, 'urlopen', unguarded_opener)
        with pytest.raises(ValueError, match='redirected outside HTTPS'):
            materialize(manifest, out, public_base=base)
        assert http_hits == [] and sleeps == []
    finally:
        https_srv.shutdown()
        https_srv.server_close()
        https_thr.join(timeout=5)
        http_srv.shutdown()
        http_srv.server_close()
        http_thr.join(timeout=5)


def test_public_readback_retries_close_delimited_short_eof_without_reuploading(tmp_path, monkeypatch):
    from scripts.releases import r2

    base = 'https://assets.example'
    key = 'releases/stable/index.html'
    url = f'{base}/{key}'
    page = b'<html>stable-release-downloads-page</html>'
    sleeps: list[float] = []
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    bytes_calls = 0

    def close_delimited_bytes(req, timeout=None):
        nonlocal bytes_calls
        bytes_calls += 1
        if bytes_calls < 3:
            return _FakeResponse(url, [page[:12]], headers={})
        return _FakeResponse(url, [page], headers={})

    _patch_https_transport(monkeypatch, close_delimited_bytes)
    artifacts._verify_public_bytes(base, key, page)
    assert bytes_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    pointer_file = tmp_path / 'stable.appinstaller'
    pointer_body = b'<AppInstaller Version="1.2.3.0"/>'
    pointer_file.write_bytes(pointer_body)
    uploads: list[str] = []
    monkeypatch.setattr(r2, 'put', lambda **kw: uploads.append(kw['key']))
    pointer_calls = 0

    def close_delimited_pointer(req, timeout=None):
        nonlocal pointer_calls
        pointer_calls += 1
        if pointer_calls < 3:
            return _FakeResponse(url, [pointer_body[:10]], headers={})
        return _FakeResponse(url, [pointer_body], headers={})

    _patch_https_transport(monkeypatch, close_delimited_pointer)
    publish_pointer = artifacts._pointer_publisher('v1.2.3', base)
    publish_pointer(key, pointer_file)
    assert uploads == [key]
    assert pointer_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    short_calls = 0

    def always_short_close_delimited(req, timeout=None):
        nonlocal short_calls
        short_calls += 1
        return _FakeResponse(url, [b'short'], headers={})

    _patch_https_transport(monkeypatch, always_short_close_delimited)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        artifacts._verify_public_bytes(base, key, page)
    assert short_calls == 4 and sleeps == [1.0, 2.0, 4.0]

    sleeps.clear()
    chunked_calls = 0

    def chunked_stale_bytes(req, timeout=None):
        nonlocal chunked_calls
        chunked_calls += 1
        return _FakeResponse(url, [b'<html>stale</html>'], headers={'Transfer-Encoding': 'chunked'}, chunked=True)

    _patch_https_transport(monkeypatch, chunked_stale_bytes)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        artifacts._verify_public_bytes(base, key, page)
    assert chunked_calls == 1 and sleeps == []

    sleeps.clear()
    chunked_pointer_calls = 0

    def chunked_stale_pointer(req, timeout=None):
        nonlocal chunked_pointer_calls
        chunked_pointer_calls += 1
        return _FakeResponse(url, [b'<old/>'], headers={'Transfer-Encoding': 'chunked'}, chunked=True)

    _patch_https_transport(monkeypatch, chunked_stale_pointer)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        publish_pointer(key, pointer_file, upload=False)
    assert chunked_pointer_calls == 1 and sleeps == []


@pytest.mark.parametrize('raw_length', ['1_024', '+1024', ' 1024 '])
def test_head_readback_rejects_malformed_content_length_strings(monkeypatch, raw_length):
    base = 'https://assets.example'
    key = 'releases/darwin/stable/HermesBundled-mac-arm64.dmg'
    url = f'{base}/{key}'
    calls = 0
    sleeps: list[float] = []

    def malformed_head(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResponse(url, [], headers={'Content-Length': raw_length})

    _patch_https_transport(monkeypatch, malformed_head)
    monkeypatch.setattr(time, 'sleep', sleeps.append)
    with pytest.raises(ValueError, match=f'Channel read-back differs: {key}'):
        artifacts._verify_public_head_size(base, key, 1024)
    assert calls == 1 and sleeps == []


@pytest.mark.platforms('posix')
@pytest.mark.parametrize(('mask', 'expected_mode'), [(0o022, 0o644), (0o027, 0o640)])
def test_materialize_preserves_umask_default_file_mode(tmp_path, monkeypatch, mask, expected_mode):
    base = 'https://assets.example'
    payload = b'mode-check-payload'
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']

    _patch_https_transport(
        monkeypatch,
        lambda req, timeout=None: _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))}),
    )
    previous_mask = os.umask(mask)
    try:
        out = tmp_path / f'out-{mask:03o}'
        materialize(manifest, out, public_base=base)
    finally:
        os.umask(previous_mask)

    target = out / manifest['files'][0]['path']
    assert target.read_bytes() == payload
    assert stat.S_IMODE(target.stat().st_mode) == expected_mode


@pytest.mark.platforms('posix')
def test_materialize_preserves_existing_regular_target_mode(tmp_path, monkeypatch):
    base = 'https://assets.example'
    payload = b'updated-mode-payload'
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']

    out = tmp_path / 'existing-0600'
    out.mkdir()
    target = out / manifest['files'][0]['path']
    target.write_bytes(b'old-content')
    os.chmod(target, 0o600)

    _patch_https_transport(
        monkeypatch,
        lambda req, timeout=None: _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))}),
    )
    previous_mask = os.umask(0o022)
    try:
        materialize(manifest, out, public_base=base)
    finally:
        os.umask(previous_mask)

    assert target.read_bytes() == payload
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert [p.name for p in out.iterdir()] == [target.name]


@pytest.mark.platforms('posix')
def test_materialize_strips_special_mode_bits_when_replacing_target(tmp_path, monkeypatch):
    base = 'https://assets.example'
    # Exceed io.DEFAULT_BUFFER_SIZE so write(2) flushes before fchmod rather than on close.
    payload = b'x' * (io.DEFAULT_BUFFER_SIZE * 2)
    manifest = _single_file_manifest(base, payload)
    url = manifest['files'][0]['url']

    out = tmp_path / 'existing-4755'
    out.mkdir()
    target = out / manifest['files'][0]['path']
    target.write_bytes(b'old-content')
    os.chmod(target, 0o4755)
    assert stat.S_IMODE(target.stat().st_mode) == 0o4755

    _patch_https_transport(
        monkeypatch,
        lambda req, timeout=None: _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))}),
    )
    materialize(manifest, out, public_base=base)

    assert target.read_bytes() == payload
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert [p.name for p in out.iterdir()] == [target.name]


def test_materialize_ranged_download_retries_truncated_part_and_falls_back_on_200(tmp_path, monkeypatch):
    cert_file, key_file = _write_self_signed_cert(tmp_path, 'ranged')
    payload = bytes((i * 29 + 3) & 0xFF for i in range(40_000))
    range_headers: list[str] = []
    truncated_once = False
    mode = ['ranged']
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal truncated_once
            rng = self.headers.get('Range')
            with lock:
                if rng:
                    range_headers.append(rng)
                cur_mode = mode[0]
            if cur_mode == 'ranged' and rng and rng.startswith('bytes='):
                start_s, end_s = rng[6:].split('-', 1)
                start, end = int(start_s), min(int(end_s), len(payload) - 1)
                slice_bytes = payload[start : end + 1]
                with lock:
                    should_truncate = start > 0 and not truncated_once
                    if should_truncate:
                        truncated_once = True
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(payload)}')
                self.send_header('Content-Length', str(len(slice_bytes)))
                self.send_header('ETag', '"etag-v1"')
                self.end_headers()
                if should_truncate:
                    self.wfile.write(slice_bytes[:16])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(slice_bytes)
                return
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert_file, key_file)
    server.socket = server_ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f'https://127.0.0.1:{server.server_port}'
        manifest = _single_file_manifest(base, payload)
        monkeypatch.setenv('SSL_CERT_FILE', str(cert_file))
        monkeypatch.setattr(urllib.request, '_opener', None)
        monkeypatch.setattr(artifacts, '_RANGE_DOWNLOAD_MIN_SIZE', 16_384)
        monkeypatch.setattr(artifacts, '_RANGE_PART_SIZE', 8_192)
        monkeypatch.setattr(time, 'sleep', lambda _s: None)

        out = tmp_path / 'ranged-out'
        materialize(manifest, out, public_base=base)
        assert (out / manifest['files'][0]['path']).read_bytes() == payload
        assert truncated_once is True
        assert any(h.startswith('bytes=8192-') for h in range_headers)

        mode[0] = 'full'
        out_fallback = tmp_path / 'fallback-out'
        materialize(manifest, out_fallback, public_base=base)
        assert (out_fallback / manifest['files'][0]['path']).read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_materialize_downloads_multiple_files_in_parallel_and_reuses_verified_root(tmp_path, monkeypatch):
    base = 'https://assets.example'
    p1, p2 = b'first-artifact-bytes' * 32, b'second-artifact-bytes' * 32
    m = _single_file_manifest(base, p1, filename='one.dmg')
    m['files'].append({
        'path': 'two.zip',
        'size': len(p2),
        'sha256': hashlib.sha256(p2).hexdigest(),
        'url': f'{base}/releases/tag/rc.2-v1.2.3/two.zip',
    })
    barrier = threading.Barrier(2, timeout=3.0)
    fetched: list[str] = []
    lock = threading.Lock()

    def parallel_handler(req, timeout=None):
        with lock:
            fetched.append(req.full_url)
        barrier.wait()
        body = p1 if req.full_url.endswith('/one.dmg') else p2
        return _FakeResponse(req.full_url, [body], headers={'Content-Length': str(len(body))})

    _patch_https_transport(monkeypatch, parallel_handler)
    verified = tmp_path / 'verified'
    materialize(m, verified, public_base=base)
    assert (verified / 'one.dmg').read_bytes() == p1
    assert (verified / 'two.zip').read_bytes() == p2
    assert len(fetched) == 2

    fetched.clear()
    reused = tmp_path / 'reused'
    _patch_https_transport(monkeypatch, lambda req, timeout=None: (_ for _ in ()).throw(AssertionError('unexpected HTTP')))
    materialize(m, reused, public_base=base, verified_root=verified)
    assert (reused / 'one.dmg').read_bytes() == p1
    assert (reused / 'two.zip').read_bytes() == p2

    # Corrupted verified copy must not be trusted; falls back to HTTPS download.
    (verified / 'one.dmg').write_bytes(b'corrupt' + b'x' * (len(p1) - 7))
    fallback_hits: list[str] = []

    def fallback_handler(req, timeout=None):
        fallback_hits.append(req.full_url)
        return _FakeResponse(req.full_url, [p1], headers={'Content-Length': str(len(p1))})

    _patch_https_transport(monkeypatch, fallback_handler)
    repaired = tmp_path / 'repaired'
    materialize(m, repaired, public_base=base, verified_root=verified)
    assert (repaired / 'one.dmg').read_bytes() == p1
    assert (repaired / 'two.zip').read_bytes() == p2
    assert len(fallback_hits) == 1 and fallback_hits[0].endswith('/one.dmg')

