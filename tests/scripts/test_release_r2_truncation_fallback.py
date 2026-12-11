"""Contract tests for R2 ranged download fallback on truncated parts."""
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

    port, _accepted, close = _stalling_tcp_server(serve)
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

    chunked_payload = os.urandom(2 * 1024 + 517)
    chunked_digest = hashlib.sha256(chunked_payload).hexdigest()
    chunked_last_range = f"bytes=2048-{len(chunked_payload) - 1}"
    chunked_single_hits = [0]
    chunked_mode = ["complete_oversized_chunk"]

    def serve_oversized_chunked(conn, _release):
        try:
            headers = _parse_http_request_headers(conn)
            if not headers:
                return
            rng = headers.get("range")
            if rng == chunked_last_range:
                oversized = chunked_payload[2048:] + b"X"
                if chunked_mode[0] == "complete_oversized_chunk":
                    body_wire = f"{len(oversized):x}\r\n".encode() + oversized + b"\r\n"
                else:
                    # Declared 519-byte chunk truncated after 518 bytes (mid-chunk EOF).
                    body_wire = f"{len(oversized) + 1:x}\r\n".encode() + oversized
                resp = (
                    f"HTTP/1.1 206 Partial Content\r\n"
                    f"Content-Range: bytes 2048-{len(chunked_payload) - 1}/{len(chunked_payload)}\r\n"
                    f"Transfer-Encoding: chunked\r\n\r\n"
                ).encode() + body_wire
                _send_ignoring_reset(conn, resp)
                return
            if rng is not None:
                start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
                start, end = int(start_s), int(end_s)
                body = chunked_payload[start:end + 1]
                _send_ignoring_reset(
                    conn,
                    f"HTTP/1.1 206 Partial Content\r\n"
                    f"Content-Range: bytes {start}-{end}/{len(chunked_payload)}\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body,
                )
                return
            with lock:
                chunked_single_hits[0] += 1
            _send_ignoring_reset(
                conn,
                f"HTTP/1.1 200 OK\r\nContent-Length: {len(chunked_payload)}\r\n\r\n".encode()
                + chunked_payload,
            )
        finally:
            conn.close()

    port, _accepted, close = _stalling_tcp_server(serve_oversized_chunked)
    try:
        for mode_name in ("complete_oversized_chunk", "mid_chunk_oversized"):
            chunked_mode[0] = mode_name
            chunked_target = tmp_path / mode_name / "out.AppImage"
            chunked_target.parent.mkdir()
            chunked_target.write_bytes(b"existing verified")
            with pytest.raises(ValueError, match="exceeded expected length"):
                r2.download_public_object(
                    f"http://127.0.0.1:{port}/hermes-releases",
                    f"releases/tag/v1.2.3/{mode_name}.AppImage",
                    chunked_target,
                    expected_size=len(chunked_payload),
                    expected_sha256=chunked_digest,
                    part_size=1024,
                    ranged=True,
                )
            assert chunked_single_hits[0] == 0
            assert chunked_target.read_bytes() == b"existing verified"
            assert list(chunked_target.parent.iterdir()) == [chunked_target]
    finally:
        close()
