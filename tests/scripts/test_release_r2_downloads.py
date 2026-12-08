"""Contract tests for R2 download retries, concurrency slots, and stall recovery."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading

import pytest

from scripts.releases import r2, r2_multipart
from tests.scripts import test_release_r2 as _r2_tests
from tests.scripts.test_release_r2 import AKID, NOW, SECRET, _R2StubHandler, _stalling_tcp_server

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


@pytest.mark.parametrize(
    ("cache_status", "age", "protocol"),
    [
        ("MISS", None, "HTTP/1.1"),
        ("EXPIRED", None, "HTTP/1.1"),
        ("REVALIDATED", None, "HTTP/1.1"),
        ("UPDATING", None, "HTTP/1.1"),
        ("HIT", "0", "HTTP/1.1"),
        ("miss", None, "HTTP/1.0"),
        ("hit", " 0 ", "HTTP/1.0"),
    ],
)
def test_ranged_download_falls_back_to_single_stream_on_cdn_cache_fill_headers(
    request, tmp_path, monkeypatch, capsys, cache_status, age, protocol
):
    import contextlib

    server = request.getfixturevalue("r2_server")
    payload = os.urandom(3 * 16384 + 123)
    digest = hashlib.sha256(payload).hexdigest()
    key = f"releases/tag/v1.2.3/cdn-fill-{cache_status.lower()}-{age or 'none'}-{protocol}.dmg"
    server.store[key] = (payload, '"cdn-fill"')

    monkeypatch.setattr(_R2StubHandler, "protocol_version", protocol)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    clock = [5000.0]
    monkeypatch.setattr(r2.time, "monotonic", lambda: clock[0])
    seen_ranges: list[str | None] = []

    def cdn_filling_get(handler):
        rng = handler.headers.get("Range")
        seen_ranges.append(rng)
        headers = {"etag": '"cdn-fill"', "CF-Cache-Status": cache_status}
        if age is not None:
            headers["Age"] = age
        if rng is not None:
            start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
            start, end = int(start_s), min(int(end_s), len(payload) - 1)
            headers["content-range"] = f"bytes {start}-{end}/{len(payload)}"
            try:
                handler._send(206, payload[start:end + 1], headers)
            except OSError:
                pass
            return
        clock[0] += r2_multipart.DOWNLOAD_PART_TIMEOUT + 30.0
        handler._send(200, payload, headers)

    opened = threading.local()
    left_open: list[object] = []

    class CheckedPool(r2_multipart._RangedSlotPool):
        @contextlib.contextmanager
        def slot(self, *cancels):
            with super().slot(*cancels):
                opened.sockets = []
                try:
                    yield
                finally:
                    left_open.extend(sock for sock in opened.sockets if sock.fileno() != -1)
                    del opened.sockets

    real_connection = r2._connection

    def tracked_connection(url, timeout):
        conn = real_connection(url, timeout)
        real_connect = conn.connect

        def connect():
            real_connect()
            if hasattr(opened, "sockets"):
                opened.sockets.append(conn.sock)

        conn.connect = connect
        return conn

    monkeypatch.setattr(_R2StubHandler, "do_GET", cdn_filling_get)
    monkeypatch.setattr(r2_multipart, "_RANGED_SLOTS", CheckedPool(6))
    monkeypatch.setattr(r2, "_connection", tracked_connection)
    capsys.readouterr()

    target = tmp_path / "cold-cdn.dmg"
    with r2.time_budget(600.0):
        r2.download_public_object(
            f"http://127.0.0.1:{server.server_port}/hermes-releases",
            key,
            target,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=16384,
            ranged=True,
        )
    assert target.read_bytes() == payload
    assert seen_ranges == ["bytes=0-16383", None]
    assert left_open == []
    err = capsys.readouterr().err
    assert "CF-Cache-Status" in err
    assert "falling back to single-stream GET" in err


@pytest.mark.parametrize(
    ("cache_status", "age"),
    [
        ("DYNAMIC", None),
        ("BYPASS", None),
        ("HIT", "42"),
        ("HIT", None),
    ],
)
def test_ranged_download_stays_parallel_on_dynamic_and_warm_cdn_hit(
    request, tmp_path, monkeypatch, cache_status, age
):
    server = request.getfixturevalue("r2_server")
    payload = os.urandom(4 * 1024 + 55)
    digest = hashlib.sha256(payload).hexdigest()
    key = f"releases/tag/v1.2.3/parallel-{cache_status.lower()}-{age or 'none'}.msix"
    server.store[key] = (payload, '"warm"')

    original_get = _R2StubHandler.do_GET
    seen_ranges: list[str | None] = []
    lock = threading.Lock()
    four_parallel = threading.Barrier(4, timeout=3.0)

    def parallel_cdn_get(handler):
        rng = handler.headers.get("Range")
        with lock:
            seen_ranges.append(rng)
        if rng and rng != "bytes=0-1023":
            four_parallel.wait()
        meta = server.metadata.setdefault(key, {})
        meta["CF-Cache-Status"] = cache_status
        if age is not None:
            meta["Age"] = age
        else:
            meta.pop("Age", None)
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", parallel_cdn_get)
    target = tmp_path / "warm.msix"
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
    assert len(seen_ranges) == 5
    assert all(rng is not None for rng in seen_ranges)


def test_ranged_download_falls_back_to_single_stream_after_part_read_timeout(tmp_path, monkeypatch, capsys):
    payload = os.urandom(2 * 1024 + 517)
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/stalled-part.dmg"

    lock = threading.Lock()
    stalled_attempts = [0]
    single_hits = [0]
    single_amz_dates: list[str] = []

    def serve(conn, release):
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = conn.recv(4096)
            if not chunk:
                return
            req += chunk
        lines = req.decode("iso-8859-1").split("\r\n")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        rng = headers.get("range")
        if rng == "bytes=0-1023":
            body = payload[:1024]
            resp = (
                f"HTTP/1.1 206 Partial Content\r\n"
                f"CF-Cache-Status: HIT\r\n"
                f"Age: 10\r\n"
                f"Content-Range: bytes 0-1023/{len(payload)}\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode() + body
            conn.sendall(resp)
            return
        if rng == "bytes=1024-2047":
            body = payload[1024:2048]
            resp = (
                f"HTTP/1.1 206 Partial Content\r\n"
                f"Content-Range: bytes 1024-2047/{len(payload)}\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode() + body
            conn.sendall(resp)
            return
        if rng == f"bytes=2048-{len(payload) - 1}":
            with lock:
                stalled_attempts[0] += 1
            header = (
                f"HTTP/1.1 206 Partial Content\r\n"
                f"Content-Range: bytes 2048-{len(payload) - 1}/{len(payload)}\r\n"
                f"Content-Length: {len(payload) - 2048}\r\n\r\n"
            ).encode()
            try:
                conn.sendall(header)
            except OSError:
                return
            release.wait(timeout=10.0)
            return
        with lock:
            single_hits[0] += 1
            if "x-amz-date" in headers:
                single_amz_dates.append(headers["x-amz-date"])
        resp = (
            f"HTTP/1.1 200 OK\r\n"
            f"Content-Length: {len(payload)}\r\n\r\n"
        ).encode() + payload
        conn.sendall(resp)

    port, _accepted, close = _stalling_tcp_server(serve)
    real_download_file = r2_multipart.download_file
    monkeypatch.setattr(
        r2_multipart,
        "download_file",
        lambda *a, **kw: real_download_file(*a, part_idle_timeout=0.15, **kw),
    )
    monkeypatch.setattr(r2, "_CANCEL_POLL_INTERVAL", 0.05)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    try:
        capsys.readouterr()
        target = tmp_path / "pub" / "stalled-part.dmg"
        target.parent.mkdir()
        target.write_bytes(b"prior verified bytes")
        r2.download_public_object(
            f"http://127.0.0.1:{port}/hermes-releases",
            key,
            target,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
        assert target.read_bytes() == payload
        assert list(target.parent.iterdir()) == [target]
        assert stalled_attempts[0] == r2_multipart.DOWNLOAD_PART_ATTEMPTS
        assert single_hits[0] == 1
        err = capsys.readouterr().err
        assert "parallel ranged download timed out" in err
        assert "falling back to single-stream GET" in err

        stamp_counter = [0]

        def fresh_stamp():
            with lock:
                stamp_counter[0] += 1
                return f"20150830T1258{stamp_counter[0]:02d}Z"

        monkeypatch.setattr(r2, "amz_timestamp", fresh_stamp)
        signed_target = tmp_path / "signed" / "stalled-part.dmg"
        r2.download_object(
            {"access_key_id": AKID, "secret_key": SECRET},
            f"http://127.0.0.1:{port}",
            "hermes-releases",
            key,
            signed_target,
            NOW,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
        assert signed_target.read_bytes() == payload
        assert len(single_amz_dates) == 1
        assert single_amz_dates[0] != NOW
    finally:
        close()


def test_ranged_timeout_fallback_respects_outer_budget_cancellation_and_integrity(tmp_path, monkeypatch, capsys):
    payload = os.urandom(2 * 1024 + 211)
    corrupt = payload[:-1] + bytes([payload[-1] ^ 0xFF])
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/fallback-guards.dmg"

    lock = threading.Lock()
    single_hits = [0]
    serve_corrupt = [False]

    def serve(conn, release):
        req = b""
        while b"\r\n\r\n" not in req:
            chunk = conn.recv(4096)
            if not chunk:
                return
            req += chunk
        rng = None
        for line in req.decode("iso-8859-1").split("\r\n")[1:]:
            if line.lower().startswith("range:"):
                rng = line.split(":", 1)[1].strip()
                break
        if rng == "bytes=0-1023":
            body = payload[:1024]
            conn.sendall(
                f"HTTP/1.1 206 Partial Content\r\n"
                f"Content-Range: bytes 0-1023/{len(payload)}\r\n"
                f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            return
        if rng is not None:
            start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
            start, end = int(start_s), min(int(end_s), len(payload) - 1)
            header = (
                f"HTTP/1.1 206 Partial Content\r\n"
                f"Content-Range: bytes {start}-{end}/{len(payload)}\r\n"
                f"Content-Length: {end - start + 1}\r\n\r\n".encode()
            )
            try:
                conn.sendall(header)
            except OSError:
                return
            release.wait(timeout=10.0)
            return
        with lock:
            single_hits[0] += 1
        body = corrupt if serve_corrupt[0] else payload
        conn.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)

    port, _accepted, close = _stalling_tcp_server(serve)
    monkeypatch.setattr(r2, "_CANCEL_POLL_INTERVAL", 0.05)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    try:
        capsys.readouterr()
        with pytest.raises(TimeoutError), r2.time_budget(0.25):
            r2.download_public_object(
                f"http://127.0.0.1:{port}/hermes-releases",
                key,
                tmp_path / "budget" / "out.dmg",
                expected_size=len(payload),
                expected_sha256=digest,
                part_size=1024,
                ranged=True,
            )
        assert single_hits[0] == 0
        assert "falling back to single-stream GET" not in capsys.readouterr().err

        cancel = threading.Event()

        def timeout_while_cancelling(*_args, **_kwargs):
            cancel.set()
            raise TimeoutError("The read operation timed out")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(r2_multipart, "download_file", timeout_while_cancelling)
            token = r2._ACTIVE_CANCELS.set((cancel,))
            try:
                with pytest.raises(r2._DownloadCancelled):
                    r2.download_public_object(
                        f"http://127.0.0.1:{port}/hermes-releases",
                        key,
                        tmp_path / "cancelled" / "out.dmg",
                        expected_size=len(payload),
                        expected_sha256=digest,
                        part_size=1024,
                        ranged=True,
                    )
            finally:
                r2._ACTIVE_CANCELS.reset(token)
        assert single_hits[0] == 0
        assert "falling back to single-stream GET" not in capsys.readouterr().err

        serve_corrupt[0] = True
        real_download_file = r2_multipart.download_file
        monkeypatch.setattr(
            r2_multipart,
            "download_file",
            lambda *a, **kw: real_download_file(*a, part_idle_timeout=0.15, **kw),
        )
        guarded = tmp_path / "guarded" / "out.dmg"
        guarded.parent.mkdir()
        guarded.write_bytes(b"keep verified")
        with pytest.raises(ValueError, match="checksum mismatch"):
            r2.download_public_object(
                f"http://127.0.0.1:{port}/hermes-releases",
                key,
                guarded,
                expected_size=len(payload),
                expected_sha256=digest,
                part_size=1024,
                ranged=True,
            )
        assert single_hits[0] == 3
        assert guarded.read_bytes() == b"keep verified"
        assert list(guarded.parent.iterdir()) == [guarded]
    finally:
        close()


def _parse_http_request_headers(conn) -> dict[str, str]:
    req = b""
    while b"\r\n\r\n" not in req:
        chunk = conn.recv(4096)
        if not chunk:
            return {}
        req += chunk
    headers: dict[str, str] = {}
    for line in req.decode("iso-8859-1").split("\r\n")[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return headers


def _send_ignoring_reset(conn, data: bytes) -> None:
    try:
        conn.sendall(data)
    except OSError:
        pass


@pytest.mark.parametrize("mode", ["part_eof", "chunk0_short", "part_chunked_eof"])
def test_ranged_download_falls_back_to_single_stream_after_part_truncation(tmp_path, monkeypatch, capsys, mode):
    import contextlib

    payload = os.urandom(2 * 1024 + 517)
    digest = hashlib.sha256(payload).hexdigest()
    key = f"releases/tag/v1.2.3/truncated-{mode}.AppImage"
    last_range = f"bytes=2048-{len(payload) - 1}"
    failing_range = "bytes=0-1023" if mode == "chunk0_short" else last_range

    lock = threading.Lock()
    truncated_attempts = [0]
    single_hits = [0]
    single_amz_dates: list[str] = []
    pre_fallback_entries: list[list[str]] = []
    active_parent: list[Path] = []

    def serve(conn, _release):
        try:
            headers = _parse_http_request_headers(conn)
            if not headers:
                return
            rng = headers.get("range")
            if rng == failing_range:
                with lock:
                    truncated_attempts[0] += 1
                start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
                start, end = int(start_s), int(end_s)
                expected_len = end - start + 1
                partial = payload[start:start + expected_len // 2]
                if mode == "part_eof":
                    resp = (
                        f"HTTP/1.1 206 Partial Content\r\n"
                        f"CF-Cache-Status: DYNAMIC\r\n"
                        f"Content-Range: bytes {start}-{end}/{len(payload)}\r\n"
                        f"Content-Length: {expected_len}\r\n\r\n"
                    ).encode() + partial
                elif mode == "chunk0_short":
                    resp = (
                        f"HTTP/1.1 206 Partial Content\r\n"
                        f"CF-Cache-Status: DYNAMIC\r\n"
                        f"Content-Range: bytes {start}-{end}/{len(payload)}\r\n"
                        f"Content-Length: {len(partial)}\r\n\r\n"
                    ).encode() + partial
                else:
                    resp = (
                        f"HTTP/1.1 206 Partial Content\r\n"
                        f"CF-Cache-Status: DYNAMIC\r\n"
                        f"Content-Range: bytes {start}-{end}/{len(payload)}\r\n"
                        f"Transfer-Encoding: chunked\r\n\r\n"
                        f"{len(partial):x}\r\n"
                    ).encode() + partial + b"\r\n"
                _send_ignoring_reset(conn, resp)
                return
            if rng is not None:
                start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
                start, end = int(start_s), int(end_s)
                body = payload[start:end + 1]
                _send_ignoring_reset(
                    conn,
                    f"HTTP/1.1 206 Partial Content\r\n"
                    f"CF-Cache-Status: DYNAMIC\r\n"
                    f"Content-Range: bytes {start}-{end}/{len(payload)}\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body,
                )
                return
            with lock:
                single_hits[0] += 1
                if "x-amz-date" in headers:
                    single_amz_dates.append(headers["x-amz-date"])
                if active_parent:
                    pre_fallback_entries.append(sorted(p.name for p in active_parent[0].iterdir()))
            _send_ignoring_reset(
                conn,
                f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\n\r\n".encode() + payload,
            )
        finally:
            conn.close()

    opened = threading.local()
    left_open: list[object] = []

    class CheckedPool(r2_multipart._RangedSlotPool):
        @contextlib.contextmanager
        def slot(self, *cancels):
            with super().slot(*cancels):
                opened.sockets = []
                try:
                    yield
                finally:
                    with lock:
                        left_open.extend(sock for sock in opened.sockets if sock.fileno() != -1)
                    del opened.sockets

    real_connection = r2._connection

    def tracked_connection(url, timeout):
        conn = real_connection(url, timeout)
        real_connect = conn.connect

        def connect():
            real_connect()
            if hasattr(opened, "sockets"):
                opened.sockets.append(conn.sock)

        conn.connect = connect
        return conn

    port, _accepted, close = _stalling_tcp_server(serve)
    monkeypatch.setattr(r2_multipart, "_RANGED_SLOTS", CheckedPool(6))
    monkeypatch.setattr(r2, "_connection", tracked_connection)
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    try:
        capsys.readouterr()
        target = tmp_path / "pub" / f"truncated-{mode}.AppImage"
        target.parent.mkdir()
        target.write_bytes(b"prior verified bytes")
        active_parent[:] = [target.parent]
        r2.download_public_object(
            f"http://127.0.0.1:{port}/hermes-releases",
            key,
            target,
            expected_size=len(payload),
            expected_sha256=digest,
            part_size=1024,
            ranged=True,
        )
        assert target.read_bytes() == payload
        assert list(target.parent.iterdir()) == [target]
        assert pre_fallback_entries == [[target.name]]
        assert left_open == []
        assert truncated_attempts[0] == r2_multipart.DOWNLOAD_PART_ATTEMPTS
        assert single_hits[0] == 1
        err = capsys.readouterr().err
        assert "parallel ranged download truncated" in err
        assert "falling back to single-stream GET" in err

        if mode == "part_eof":
            stamp_counter = [0]

            def fresh_stamp():
                with lock:
                    stamp_counter[0] += 1
                    return f"20150830T1259{stamp_counter[0]:02d}Z"

            monkeypatch.setattr(r2, "amz_timestamp", fresh_stamp)
            signed_target = tmp_path / "signed" / "truncated.AppImage"
            signed_target.parent.mkdir()
            active_parent[:] = [signed_target.parent]
            r2.download_object(
                {"access_key_id": AKID, "secret_key": SECRET},
                f"http://127.0.0.1:{port}",
                "hermes-releases",
                key,
                signed_target,
                NOW,
                expected_size=len(payload),
                expected_sha256=digest,
                part_size=1024,
                ranged=True,
            )
            assert signed_target.read_bytes() == payload
            assert list(signed_target.parent.iterdir()) == [signed_target]
            assert pre_fallback_entries[-1] == []
            assert len(single_amz_dates) == 1
            assert single_amz_dates[0] != NOW
    finally:
        close()


def test_ranged_truncation_fallback_respects_outer_budget_cancellation_and_integrity(tmp_path, monkeypatch, capsys):
    payload = os.urandom(1024 + 211)
    corrupt = payload[:-1] + bytes([payload[-1] ^ 0xFF])
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/trunc-guards.AppImage"

    lock = threading.Lock()
    single_hits = [0]
    single_mode = ["good"]

    def serve(conn, _release):
        try:
            headers = _parse_http_request_headers(conn)
            if not headers:
                return
            rng = headers.get("range")
            if rng == "bytes=0-1023":
                body = payload[:1024]
                _send_ignoring_reset(
                    conn,
                    f"HTTP/1.1 206 Partial Content\r\n"
                    f"Content-Range: bytes 0-1023/{len(payload)}\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body,
                )
                return
            if rng is not None:
                start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
                start, end = int(start_s), int(end_s)
                expected_len = end - start + 1
                partial = payload[start:start + expected_len // 2]
                _send_ignoring_reset(
                    conn,
                    f"HTTP/1.1 206 Partial Content\r\n"
                    f"Content-Range: bytes {start}-{end}/{len(payload)}\r\n"
                    f"Content-Length: {expected_len}\r\n\r\n".encode()
                    + partial,
                )
                return
            with lock:
                single_hits[0] += 1
                mode = single_mode[0]
            if mode == "corrupt":
                body = corrupt
                declared = len(corrupt)
            elif mode == "short":
                body = payload[:-100]
                declared = len(payload)
            else:
                body = payload
                declared = len(payload)
            _send_ignoring_reset(
                conn,
                f"HTTP/1.1 200 OK\r\nContent-Length: {declared}\r\n\r\n".encode() + body,
            )
        finally:
            conn.close()

    port, _accepted, close = _stalling_tcp_server(serve)
    try:
        clock = [1000.0]

        def expire_during_retry(_delay, _events):
            clock[0] += 31.0
            return False

        capsys.readouterr()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(r2.time, "monotonic", lambda: clock[0])
            mp.setattr(r2, "_wait_for_retry", expire_during_retry)
            with pytest.raises(ValueError, match="Ranged part truncated"), r2.time_budget(30.0):
                r2.download_public_object(
                    f"http://127.0.0.1:{port}/hermes-releases",
                    key,
                    tmp_path / "budget" / "out.AppImage",
                    expected_size=len(payload),
                    expected_sha256=digest,
                    part_size=1024,
                    ranged=True,
                )
        assert single_hits[0] == 0
        assert "falling back to single-stream GET" not in capsys.readouterr().err

        monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
        cancel = threading.Event()
        real_download_file = r2_multipart.download_file

        def truncate_while_cancelling(*args, **kwargs):
            try:
                return real_download_file(*args, **kwargs)
            except ValueError:
                cancel.set()
                raise

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(r2_multipart, "download_file", truncate_while_cancelling)
            token = r2._ACTIVE_CANCELS.set((cancel,))
            try:
                with pytest.raises(r2._DownloadCancelled):
                    r2.download_public_object(
                        f"http://127.0.0.1:{port}/hermes-releases",
                        key,
                        tmp_path / "cancelled" / "out.AppImage",
                        expected_size=len(payload),
                        expected_sha256=digest,
                        part_size=1024,
                        ranged=True,
                    )
            finally:
                r2._ACTIVE_CANCELS.reset(token)
        assert single_hits[0] == 0
        assert "falling back to single-stream GET" not in capsys.readouterr().err

        for bad_mode, expected_total in (("corrupt", 3), ("short", 6)):
            single_mode[0] = bad_mode
            guarded = tmp_path / f"guarded-{bad_mode}" / "out.AppImage"
            guarded.parent.mkdir()
            guarded.write_bytes(b"keep verified")
            with pytest.raises(ValueError, match="checksum mismatch"):
                r2.download_public_object(
                    f"http://127.0.0.1:{port}/hermes-releases",
                    key,
                    guarded,
                    expected_size=len(payload),
                    expected_sha256=digest,
                    part_size=1024,
                    ranged=True,
                )
            assert single_hits[0] == expected_total
            assert guarded.read_bytes() == b"keep verified"
            assert list(guarded.parent.iterdir()) == [guarded]
    finally:
        close()


def test_ranged_non_truncation_transfer_mismatches_do_not_fall_back(request, tmp_path, monkeypatch):
    server = request.getfixturevalue("r2_server")
    payload = os.urandom(2 * 1024 + 100)
    corrupt = payload[:-1] + bytes([payload[-1] ^ 0xFF])
    digest = hashlib.sha256(payload).hexdigest()
    key = "releases/tag/v1.2.3/non-truncation.AppImage"
    server.store[key] = (payload, '"nt"')

    original_get = _R2StubHandler.do_GET
    monkeypatch.setattr(r2, "_wait_for_retry", lambda _delay, events: not any(e.is_set() for e in events))
    single_hits = [0]
    lock = threading.Lock()
    fault = ["oversized"]

    def faulty_get(handler):
        rng = handler.headers.get("Range")
        if rng is None:
            with lock:
                single_hits[0] += 1
            original_get(handler)
            return
        if fault[0] == "oversized" and rng == "bytes=1024-2047":
            handler._send(206, payload[1024:2048] + b"X" * 64, {"content-range": f"bytes 1024-2047/{len(payload)}"})
            return
        if fault[0] == "bad_range" and rng == "bytes=1024-2047":
            handler._send(206, payload[1024:2048], {"content-range": f"bytes 0-1023/{len(payload)}"})
            return
        if fault[0] == "corrupt_whole":
            start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
            start, end = int(start_s), min(int(end_s), len(corrupt) - 1)
            handler._send(206, corrupt[start:end + 1], {"content-range": f"bytes {start}-{end}/{len(corrupt)}"})
            return
        original_get(handler)

    monkeypatch.setattr(_R2StubHandler, "do_GET", faulty_get)
    for case, pattern in (
        ("oversized", "exceeded expected length"),
        ("bad_range", "Content-Range"),
        ("corrupt_whole", "checksum mismatch"),
    ):
        fault[0] = case
        target = tmp_path / case / "out.AppImage"
        target.parent.mkdir()
        target.write_bytes(b"existing verified")
        with pytest.raises(ValueError, match=pattern):
            r2.download_public_object(
                f"http://127.0.0.1:{server.server_port}/hermes-releases",
                key,
                target,
                expected_size=len(payload),
                expected_sha256=digest,
                part_size=1024,
                ranged=True,
            )
        assert single_hits[0] == 0
        assert target.read_bytes() == b"existing verified"
        assert list(target.parent.iterdir()) == [target]
