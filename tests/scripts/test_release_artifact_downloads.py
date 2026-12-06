"""Retry, truncation, and read-back verification for release_artifacts HTTPS downloads."""
from __future__ import annotations

import datetime
import hashlib
import http.client
import io
import ipaddress
import ssl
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
    def __init__(self, url: str, chunks: list[bytes | Exception], headers: dict[str, str] | None = None):
        self._url = url
        self._chunks = list(chunks)
        self.headers = dict(headers) if headers is not None else {}
        self.reads = 0
        self.closed = False

    def geturl(self) -> str:
        return self._url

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


def _run_truncating_tls_server(tmp_path: Path, payload: bytes, truncate_attempts: int):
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
    cert_file, key_file = tmp_path / 'tls-cert.pem', tmp_path / 'tls-key.pem'
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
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

        def log_message(self, *args):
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

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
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
            err = urllib.error.HTTPError(url, 524, 'A Timeout Occurred', hdrs=None, fp=io.BytesIO(b'edge timeout'))
            closed_errors.append(err)
            raise err
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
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

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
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

    monkeypatch.setattr(urllib.request, 'urlopen', chunked_oversize)
    monkeypatch.setattr(time, 'sleep', sleeps.append)

    out = tmp_path / 'chunked-over'
    with pytest.raises(ValueError, match='Artifact digest mismatch') as exc_info:
        materialize(manifest, out, public_base=base)
    assert str(len(expected)) in str(exc_info.value)
    assert all(resp.reads == 2 for resp in responses)
    assert list(out.iterdir()) == []

    header_responses: list[_FakeResponse] = []
    sleeps.clear()

    def header_oversize(req, timeout=None):
        resp = _FakeResponse(url, [b'x' * 100], headers={'Content-Length': '100'})
        header_responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, 'urlopen', header_oversize)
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

    monkeypatch.setattr(urllib.request, 'urlopen', redirect_http)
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
        raise urllib.error.HTTPError(url, 404, 'Not Found', hdrs=None, fp=io.BytesIO())

    monkeypatch.setattr(urllib.request, 'urlopen', not_found)
    with pytest.raises(urllib.error.HTTPError) as http_err:
        materialize(manifest, tmp_path / 'not-found', public_base=base)
    assert http_err.value.code == 404 and calls == 1 and sleeps == []

    calls = 0

    def bad_tls(req, timeout=None):
        nonlocal calls
        calls += 1
        raise urllib.error.URLError(ssl.SSLCertVerificationError('certificate verify failed'))

    monkeypatch.setattr(urllib.request, 'urlopen', bad_tls)
    with pytest.raises(urllib.error.URLError):
        materialize(manifest, tmp_path / 'bad-tls', public_base=base)
    assert calls == 1 and sleeps == []

    calls = 0

    def good_response(req, timeout=None):
        nonlocal calls
        calls += 1
        return _FakeResponse(url, [payload], headers={'Content-Length': str(len(payload))})

    monkeypatch.setattr(urllib.request, 'urlopen', good_response)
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

    monkeypatch.setattr(urllib.request, 'urlopen', mixed_recover)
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

    monkeypatch.setattr(urllib.request, 'urlopen', mixed_fail)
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
            raise urllib.error.HTTPError(url, 503, 'Unavailable', hdrs=None, fp=io.BytesIO())
        return _FakeResponse(url, [], headers={'Content-Length': '128'})

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_head)
    artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    head_calls = 0

    def stale_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        return _FakeResponse(url, [], headers={'Content-Length': '64'})

    monkeypatch.setattr(urllib.request, 'urlopen', stale_head)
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
            raise urllib.error.HTTPError(url, 502, 'Bad Gateway', hdrs=None, fp=io.BytesIO())
        return _FakeResponse(url, [expected_page], headers={'Content-Length': str(len(expected_page))})

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_bytes)
    artifacts._verify_public_bytes(base, key, expected_page)
    assert bytes_calls == 3 and sleeps == [1.0, 2.0]

    sleeps.clear()
    bytes_calls = 0

    def wrong_bytes(req, timeout=None):
        nonlocal bytes_calls
        bytes_calls += 1
        return _FakeResponse(url, [b'<html>stale!!</html>'], headers={'Content-Length': '20'})

    monkeypatch.setattr(urllib.request, 'urlopen', wrong_bytes)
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

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_pointer)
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

    monkeypatch.setattr(urllib.request, 'urlopen', mismatch_pointer)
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

    monkeypatch.setattr(urllib.request, 'urlopen', redirected_pointer)
    with pytest.raises(ValueError, match='redirected outside HTTPS'):
        publish_pointer(key, pointer_file, upload=False)
    assert pointer_calls == 1 and sleeps == []

    sleeps.clear()
    head_calls = 0

    def always_timeout_head(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        raise TimeoutError('head stalled')

    monkeypatch.setattr(urllib.request, 'urlopen', always_timeout_head)
    with pytest.raises(TimeoutError, match='head stalled'):
        artifacts._verify_public_head_size(base, key, 128)
    assert head_calls == 4 and sleeps == [1.0, 2.0, 4.0]

    sleeps.clear()
    head_calls = 0

    def not_found_readback(req, timeout=None):
        nonlocal head_calls
        head_calls += 1
        raise urllib.error.HTTPError(url, 404, 'Not Found', hdrs=None, fp=io.BytesIO())

    monkeypatch.setattr(urllib.request, 'urlopen', not_found_readback)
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

    monkeypatch.setattr(urllib.request, 'urlopen', always_timeout)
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

    monkeypatch.setattr(urllib.request, 'urlopen', always_truncated)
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

    monkeypatch.setattr(urllib.request, 'urlopen', sizeless_trunc_then_ok)
    out_sizeless = tmp_path / 'sizeless-ok'
    materialize(sizeless, out_sizeless, public_base=base)
    assert (out_sizeless / sizeless['files'][0]['path']).read_bytes() == payload
    assert sizeless_calls == 2 and sleeps == [1.0]
