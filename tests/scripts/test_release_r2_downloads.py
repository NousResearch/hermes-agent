"""Contract tests for R2 download retries, concurrency slots, and stall recovery."""
from __future__ import annotations

import hashlib
import os
import threading

import pytest

from scripts.releases import r2
from tests.scripts import test_release_r2 as _r2_tests
from tests.scripts.test_release_r2 import _R2StubHandler, _stalling_tcp_server

r2_server = _r2_tests.r2_server


@pytest.mark.parametrize("status", [408, 429, 520, 522, 524])
def test_ranged_download_retries_cloudflare_transient_statuses(request, tmp_path, monkeypatch, capsys, status):
    server = request.getfixturevalue("r2_server")
    payload = os.urandom(3 * 1024 + 101)
    digest = hashlib.sha256(payload).hexdigest()
    key = f"releases/tag/v1.2.3/cf-{status}.msix"
    server.store[key] = (payload, '"cf"')

    original_get = _R2StubHandler.do_GET
    seen: dict[str, int] = {}
    lock = threading.Lock()
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))

    def flaky_cf(handler):
        rng = handler.headers.get("Range", "")
        with lock:
            seen[rng] = seen.get(rng, 0) + 1
            count = seen[rng]
        if rng == "bytes=1024-2047" and count == 1:
            handler._send(status, b"transient edge error")
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", flaky_cf)
    capsys.readouterr()
    target = tmp_path / f"cf-{status}.msix"
    r2.download_public_object(
        f"http://127.0.0.1:{server.server_port}/hermes-releases",
        key,
        target,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert target.read_bytes() == payload
    assert seen["bytes=1024-2047"] == 2
    assert "attempt 1/" in capsys.readouterr().err


def test_ranged_download_allows_four_attempts_per_part_and_fails_fast_on_404(request, tmp_path, monkeypatch):
    server = request.getfixturevalue("r2_server")
    payload = os.urandom(3 * 1024 + 41)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/four-attempts.msix"
    server.store[key] = (payload, '"four"')

    original_get = _R2StubHandler.do_GET
    seen: dict[str, int] = {}
    lock = threading.Lock()
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))

    def fail_three_times(handler):
        rng = handler.headers.get("Range", "")
        with lock:
            seen[rng] = seen.get(rng, 0) + 1
            count = seen[rng]
        if rng == "bytes=1024-2047" and count <= 3:
            if count == 1:
                handler._send(503, b"slow down")
            elif count == 2:
                handler._send(206, payload[1024:1500], {"content-range": f"bytes 1024-2047/{len(payload)}"})
            else:
                handler._send(524, b"edge timeout")
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", fail_three_times)
    target = tmp_path / "four.msix"
    r2.download_public_object(
        f"http://127.0.0.1:{server.server_port}/hermes-releases",
        key,
        target,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert target.read_bytes() == payload
    assert seen["bytes=1024-2047"] == 4

    seen.clear()

    def permanent_404(handler):
        rng = handler.headers.get("Range", "")
        with lock:
            seen[rng] = seen.get(rng, 0) + 1
        if rng == "bytes=1024-2047":
            handler._send(404, b"NoSuchKey")
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", permanent_404)
    with pytest.raises(r2.R2RequestError) as raised:
        r2.download_public_object(
            f"http://127.0.0.1:{server.server_port}/hermes-releases",
            key,
            tmp_path / "missing.msix",
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
    assert raised.value.status == 404
    assert seen["bytes=1024-2047"] == 1


def test_ranged_download_saturates_twelve_slots_with_30s_idle_timeout(request, tmp_path, monkeypatch):
    server = request.getfixturevalue("r2_server")
    payload = os.urandom(12 * 1024 + 19)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/twelve.msix"
    server.store[key] = (payload, '"12"')

    original_get = _R2StubHandler.do_GET
    original_connection = r2._connection
    seen_timeouts: list[float] = []
    lock = threading.Lock()
    twelve_concurrent = threading.Barrier(12, timeout=3.0)

    def record_connection(url, timeout):
        with lock:
            seen_timeouts.append(timeout)
        return original_connection(url, timeout)

    def barrier_remaining(handler):
        rng = handler.headers.get("Range", "")
        if rng and rng != "bytes=0-1023":
            twelve_concurrent.wait()
        original_get(handler)

    monkeypatch.setattr(r2, "_connection", record_connection)
    monkeypatch.setattr(_R2StubHandler, "do_GET", barrier_remaining)
    target = tmp_path / "twelve.msix"
    r2.download_public_object(
        f"http://127.0.0.1:{server.server_port}/hermes-releases",
        key,
        target,
        expected_size=len(payload),
        expected_sha256=digest,
        part_size=1024,
        ranged=True,
    )
    assert target.read_bytes() == payload
    assert seen_timeouts and all(timeout <= 30.0 for timeout in seen_timeouts)


def test_download_single_bounds_idle_read_timeout_and_recovers_from_stall(request, tmp_path, monkeypatch, capsys):
    server = request.getfixturevalue("r2_server")
    payload = b"single-stream verified payload\n" * 128
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/single-bounded.msix"
    server.store[key] = (payload, '"sb"')

    original_connection = r2._connection
    seen_timeouts: list[float] = []

    def record_connection(url, timeout):
        seen_timeouts.append(timeout)
        return original_connection(url, timeout)

    monkeypatch.setattr(r2, "_connection", record_connection)
    target = tmp_path / "single.msix"
    r2.download_public_object(
        f"http://127.0.0.1:{server.server_port}/hermes-releases",
        key,
        target,
        expected_size=len(payload),
        expected_sha256=digest,
    )
    assert target.read_bytes() == payload
    assert seen_timeouts and all(timeout <= 60.0 for timeout in seen_timeouts)

    attempts = [0]
    lock = threading.Lock()

    def stall_once(conn, release):
        with lock:
            attempts[0] += 1
            num = attempts[0]
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = conn.recv(4096)
            if not chunk:
                return
            req += chunk
        if num == 1:
            release.wait(timeout=5.0)
            return
        header = f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
        conn.sendall(header + payload)

    port, _accepted, close = _stalling_tcp_server(stall_once)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    monkeypatch.setattr(r2, "_connection", lambda url, timeout: original_connection(url, min(timeout, 0.15)))
    capsys.readouterr()
    try:
        recovered = tmp_path / "recovered" / "single.msix"
        r2.download_public_object(
            f"http://127.0.0.1:{port}/hermes-releases",
            key,
            recovered,
            expected_size=len(payload),
            expected_sha256=digest,
        )
        assert recovered.read_bytes() == payload
        assert attempts[0] == 2
        assert list(recovered.parent.iterdir()) == [recovered]
        assert "attempt 1/3 failed" in capsys.readouterr().err
    finally:
        close()


def test_retry_sleep_uses_real_cancel_wait_for_single_and_nested_events(monkeypatch):
    import time

    def forbid_sleep(_delay):
        raise AssertionError("cancel-aware retry wait must not fall back to time.sleep")

    monkeypatch.setattr(r2.time, "sleep", forbid_sleep)

    # Single cancel event wakes promptly on a long retry delay.
    single = threading.Event()
    timer = threading.Timer(0.05, single.set)
    timer.start()
    try:
        started = time.monotonic()
        assert r2._retry_sleep(10.0, cancel=single) is False
        assert time.monotonic() - started < 2.0
    finally:
        timer.cancel()
        timer.join()

    # Nested cancel events (_ACTIVE_CANCELS + explicit cancel) wake when either fires.
    for trigger_outer in (True, False):
        outer = threading.Event()
        inner = threading.Event()
        target = outer if trigger_outer else inner
        token = r2._ACTIVE_CANCELS.set((outer,))
        timer = threading.Timer(0.05, target.set)
        timer.start()
        try:
            started = time.monotonic()
            assert r2._retry_sleep(10.0, cancel=inner) is False
            assert time.monotonic() - started < 2.0
        finally:
            timer.cancel()
            timer.join()
            r2._ACTIVE_CANCELS.reset(token)

    # Uncancelled short waits complete and return True.
    assert r2._retry_sleep(0.01, cancel=threading.Event()) is True
    token = r2._ACTIVE_CANCELS.set((threading.Event(),))
    try:
        assert r2._retry_sleep(0.01, cancel=threading.Event()) is True
    finally:
        r2._ACTIVE_CANCELS.reset(token)


def test_file_sha256_observes_ambient_cancellation_mid_hash(tmp_path):
    cancel = threading.Event()
    sample = tmp_path / "big.bin"
    sample.write_bytes(b"a" * (5 * 1024 * 1024))

    real_open = open
    reads = [0]

    class CancellingReader:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def readable(self):
            return True

        def read(self, n=-1):
            reads[0] += 1
            if reads[0] == 1:
                cancel.set()
            return self._inner.read(n)

        def readinto(self, b):
            reads[0] += 1
            if reads[0] == 1:
                cancel.set()
            return self._inner.readinto(b)

    token = r2._ACTIVE_CANCELS.set((cancel,))
    try:
        with pytest.raises(r2._DownloadCancelled):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr("builtins.open", lambda *a, **kw: CancellingReader(real_open(*a, **kw)))
                r2.file_sha256(sample)
    finally:
        r2._ACTIVE_CANCELS.reset(token)
    assert reads[0] == 1


def test_non_idempotent_signed_post_does_not_retry_cloudflare_524(request, monkeypatch):
    server = request.getfixturevalue("r2_server")
    original_post = _R2StubHandler.do_POST
    attempts = [0]

    def fail_524(handler):
        attempts[0] += 1
        handler._send(524, b"origin timeout")

    monkeypatch.setattr(_R2StubHandler, "do_POST", fail_524)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    try:
        with pytest.raises(r2.R2RequestError) as raised:
            r2.signed_request(
                "POST",
                f"http://127.0.0.1:{server.server_port}/hermes-releases/key?uploads=",
                creds={"access_key_id": "AKIAIOSFODNN7EXAMPLE", "secret_key": "secret"},
                now="20150830T123600Z",
            )
        assert raised.value.status == 524
        assert attempts[0] == 1
    finally:
        monkeypatch.setattr(_R2StubHandler, "do_POST", original_post)
