"""Parallel download, ranged chunk recovery, and verified-root reuse for release_artifacts."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ssl
import threading
import time
import urllib.request

from scripts.bundles import release_artifacts as artifacts
from scripts.bundles.release_artifacts import materialize
from tests.scripts.test_release_artifact_downloads import (
    _FakeResponse,
    _patch_https_transport,
    _single_file_manifest,
    _write_self_signed_cert,
)


def test_materialize_ranged_download_retries_truncated_part_and_falls_back_on_range_failure(tmp_path, monkeypatch):
    cert_file, key_file = _write_self_signed_cert(tmp_path, 'ranged')
    payload = bytes((i * 29 + 3) & 0xFF for i in range(40_000))
    range_headers: list[str] = []
    full_gets = 0
    truncated_once = False
    mode = ['ranged']
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal truncated_once, full_gets
            rng = self.headers.get('Range')
            with lock:
                if rng:
                    range_headers.append(rng)
                cur_mode = mode[0]
            if cur_mode == 'fail-high-range' and rng and not rng.startswith('bytes=0-'):
                self.send_response(503)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            if cur_mode in ('ranged', 'fail-high-range') and rng and rng.startswith('bytes='):
                start_s, end_s = rng[6:].split('-', 1)
                start, end = int(start_s), min(int(end_s), len(payload) - 1)
                slice_bytes = payload[start : end + 1]
                with lock:
                    should_truncate = cur_mode == 'ranged' and start > 0 and not truncated_once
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
            with lock:
                full_gets += 1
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

        # Persistent failure on high-offset ranges falls back cleanly to a full GET.
        mode[0] = 'fail-high-range'
        out_range_fallback = tmp_path / 'range-fallback-out'
        materialize(manifest, out_range_fallback, public_base=base)
        assert (out_range_fallback / manifest['files'][0]['path']).read_bytes() == payload
        assert full_gets == 1

        mode[0] = 'full'
        out_fallback = tmp_path / 'fallback-out'
        materialize(manifest, out_fallback, public_base=base)
        assert (out_fallback / manifest['files'][0]['path']).read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_materialize_ranged_recovers_from_cold_cdn_cache_fill_and_repeated_truncation_or_non206(
    tmp_path, monkeypatch,
):
    cert_file, key_file = _write_self_signed_cert(tmp_path, 'cdn')
    payload = bytes((i * 31 + 7) & 0xFF for i in range(40_000))
    mode = ['cf-miss']
    high_ranges: list[str] = []
    full_gets = 0
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal full_gets
            rng = self.headers.get('Range')
            with lock:
                cur_mode = mode[0]
                if rng and not rng.startswith('bytes=0-'):
                    high_ranges.append(f'{cur_mode}:{rng}')
            if rng and rng.startswith('bytes='):
                start_s, end_s = rng[6:].split('-', 1)
                start, end = int(start_s), min(int(end_s), len(payload) - 1)
                slice_bytes = payload[start : end + 1]
                if cur_mode in ('cf-miss', 'cf-age0') and start == 0:
                    self.send_response(206)
                    self.send_header('Content-Range', f'bytes {start}-{end}/{len(payload)}')
                    self.send_header('Content-Length', str(len(slice_bytes)))
                    if cur_mode == 'cf-miss':
                        self.send_header('CF-Cache-Status', 'MISS')
                    else:
                        self.send_header('CF-Cache-Status', 'HIT')
                        self.send_header('Age', '0')
                    self.end_headers()
                    self.wfile.write(slice_bytes)
                    return
                if cur_mode == 'malformed-206-first' and start == 0:
                    self.send_response(206)
                    self.send_header('Content-Length', str(len(slice_bytes)))
                    self.end_headers()
                    self.wfile.write(slice_bytes)
                    return
                if cur_mode == 'non-206-high' and start > 0:
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(payload)}')
                self.send_header('Content-Length', str(len(slice_bytes)))
                self.end_headers()
                if cur_mode == 'truncate-first' and start == 0:
                    self.wfile.write(slice_bytes[:16])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                if cur_mode == 'truncate-high' and start > 0:
                    self.wfile.write(slice_bytes[:16])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(slice_bytes)
                return
            with lock:
                full_gets += 1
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

        # Cold Cloudflare cache fills (MISS and HIT Age: 0) fall back immediately without issuing high-offset ranges.
        for label in ('cf-miss', 'cf-age0'):
            mode[0] = label
            out = tmp_path / f'out-{label}'
            materialize(manifest, out, public_base=base)
            assert (out / manifest['files'][0]['path']).read_bytes() == payload
        assert not [h for h in high_ranges if h.startswith(('cf-miss:', 'cf-age0:'))]

        # Repeated first-chunk truncation, malformed initial 206 without Content-Range,
        # repeated high-offset truncation, and unexpected non-206 on high ranges all recover via a full GET.
        for label in ('truncate-first', 'malformed-206-first', 'truncate-high', 'non-206-high'):
            mode[0] = label
            out = tmp_path / f'out-{label}'
            materialize(manifest, out, public_base=base)
            assert (out / manifest['files'][0]['path']).read_bytes() == payload
        assert full_gets == 6
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_materialize_ranged_does_not_swallow_non_https_redirect_into_fallback(tmp_path, monkeypatch):
    import pytest

    base = 'https://assets.example'
    payload = b'x' * 20_000
    manifest = _single_file_manifest(base, payload)
    monkeypatch.setattr(artifacts, '_RANGE_DOWNLOAD_MIN_SIZE', 16_384)
    monkeypatch.setattr(artifacts, '_RANGE_PART_SIZE', 8_192)
    calls = 0

    def bad_redirect(req, timeout=None, label='Artifact'):
        nonlocal calls
        calls += 1
        raise ValueError(f'{label} redirected outside HTTPS')

    monkeypatch.setattr(artifacts, '_open_public_response', bad_redirect)
    with pytest.raises(ValueError, match='redirected outside HTTPS'):
        materialize(manifest, tmp_path / 'out', public_base=base)
    assert calls == 1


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
