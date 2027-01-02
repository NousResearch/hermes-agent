"""Multipart upload and parallel ranged download transport for large release files."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import http.client
from pathlib import Path
import tempfile
import threading
from typing import BinaryIO, Callable, Iterable, cast
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

from scripts.releases.progress import log
from scripts.releases.r2 import _DownloadCancelled, _TimeBudget

DOWNLOAD_PART_SIZE = 64 * 1024 * 1024
DOWNLOAD_MAX_WORKERS = 12
DOWNLOAD_PART_TIMEOUT = 120.0
DOWNLOAD_PART_IDLE_TIMEOUT = 30.0
DOWNLOAD_PART_ATTEMPTS = 4
_CDN_CACHE_FILL_STATUSES = frozenset({"MISS", "EXPIRED", "REVALIDATED", "UPDATING"})


def _cdn_cache_fill_status(response: http.client.HTTPResponse) -> str | None:
    status = (response.getheader("CF-Cache-Status") or "").strip().upper()
    if status in _CDN_CACHE_FILL_STATUSES:
        return status
    if status == "HIT":
        age = (response.getheader("Age") or "").strip()
        if age.isdigit() and int(age) == 0:
            return "HIT (Age: 0)"
    return None


class _RangedSlotPool:
    """Process-wide cap on live ranged HTTP connections that honors cancel and outer time budgets."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._active = 0
        self._cond = threading.Condition()

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    @contextmanager
    def slot(self, *cancels: threading.Event | None):
        from . import r2

        with self._cond:
            while self._active >= self._limit:
                if r2._is_cancelled(*cancels):
                    raise _DownloadCancelled()
                budget = r2._ACTIVE_BUDGET.get()
                if budget is not None:
                    remaining = budget.deadline - r2.time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("R2 request time budget exhausted")
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            if r2._is_cancelled(*cancels):
                raise _DownloadCancelled()
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify()


_RANGED_SLOTS = _RangedSlotPool(DOWNLOAD_MAX_WORKERS)


def wake_slots() -> None:
    _RANGED_SLOTS.wake()


def _close_inside_slot(conn: http.client.HTTPConnection, response: http.client.HTTPResponse | None) -> None:
    """Close a ranged request's socket before its slot is released.

    A ``Connection: close`` response owns the socket once ``getresponse()`` returns, so
    ``conn.close()`` alone leaves an unread body (a 200 fallback probe, an error status) open
    until the response is garbage-collected, after the slot has gone to another worker."""
    if response is not None:
        response.close()
    conn.close()


def _validate_content_range(header: str | None, start: int, end: int, total: int, path: str) -> None:
    from . import r2

    expected = f"bytes {start}-{end}/{total}"
    if header is None or header.strip() != expected:
        raise r2._TransferMismatch(
            f"Unexpected Content-Range for {path}: got {header!r}, expected {expected!r}"
        )


def _stream_range_into(
    response: http.client.HTTPResponse,
    output: BinaryIO,
    write_lock: threading.Lock,
    *,
    start: int,
    expected_len: int,
    path: str,
    cancel: threading.Event | None = None,
) -> None:
    from . import r2

    write_pos = start
    received = 0
    try:
        while chunk := response.read(min(1024 * 1024, expected_len - received + 1)):
            if r2._is_cancelled(cancel):
                raise _DownloadCancelled()
            received += len(chunk)
            if received > expected_len:
                raise r2._TransferMismatch(f"Ranged part exceeded expected length: {path}")
            with write_lock:
                output.seek(write_pos)
                output.write(chunk)
            write_pos += len(chunk)
    except http.client.IncompleteRead as error:
        if received + len(error.partial) > expected_len:
            raise r2._TransferMismatch(f"Ranged part exceeded expected length: {path}") from error
        raise r2._RangedPartTruncated(f"Ranged part truncated: {path}") from error
    if received != expected_len:
        raise r2._RangedPartTruncated(f"Ranged part truncated: {path}")


def _fetch_chunk_zero(
    url: str,
    parsed_path: str,
    file: Path,
    request_headers: Callable[..., dict[str, str]],
    *,
    expected_size: int,
    part_size: int,
    object_attempt: int,
    part_timeout: float,
    part_idle_timeout: float,
) -> tuple[BinaryIO, Path] | None:
    """Probe bytes 0..part_size-1. Returns None when the origin/CDN cannot serve parallel ranges."""
    from . import r2

    end = part_size - 1
    range_header = f"bytes=0-{end}"
    write_lock = threading.Lock()
    for attempt in range(1, DOWNLOAD_PART_ATTEMPTS + 1):
        if r2._is_cancelled():
            raise _DownloadCancelled()
        fresh = not (object_attempt == 1 and attempt == 1)
        output: BinaryIO | None = None
        temporary: Path | None = None
        succeeded = False
        retryable_error: BaseException | None = None
        try:
            # Acquire a process-wide slot before entering the per-part budget so queueing never
            # burns transfer time, and keep conn.close() inside the slot scope.
            with _RANGED_SLOTS.slot(), r2.time_budget(part_timeout, per_request_timeout=part_idle_timeout):
                conn = r2._connection(url, timeout=r2._effective_timeout(part_idle_timeout))
                response: http.client.HTTPResponse | None = None
                try:
                    conn.request("GET", parsed_path, headers=request_headers(attempt, range_header, fresh_timestamp=fresh))
                    response = conn.getresponse()
                    if response.status == 200:
                        log(f"  ! {parsed_path} returned HTTP 200 for Range probe; falling back to single-stream GET")
                        return None
                    if response.status != 206:
                        raise r2.R2RequestError("GET", parsed_path, response.status)
                    _validate_content_range(response.getheader("Content-Range"), 0, end, expected_size, parsed_path)
                    # Cloudflare edge populates cacheable MISS/REVALIDATED/Age:0 objects sequentially from
                    # byte 0, stalling high-offset Range bodies until the fill catches up.
                    if cache_status := _cdn_cache_fill_status(response):
                        log(
                            f"  ! {parsed_path} returned CF-Cache-Status: {cache_status} for Range probe; "
                            "falling back to single-stream GET"
                        )
                        return None
                    handle = cast(
                        BinaryIO,
                        tempfile.NamedTemporaryFile(
                            mode="w+b", dir=file.parent, prefix=f".{file.name}.", delete=False
                        ),
                    )
                    output = handle
                    temporary = Path(handle.name)
                    handle.truncate(expected_size)
                    _stream_range_into(
                        response, handle, write_lock, start=0, expected_len=part_size, path=parsed_path,
                    )
                    succeeded = True
                    return handle, temporary
                finally:
                    _close_inside_slot(conn, response)
        except _DownloadCancelled:
            raise
        except r2.R2RequestError as error:
            if error.status not in r2._DOWNLOAD_RETRYABLE_STATUSES:
                raise
            retryable_error = error
        except (r2._TransferMismatch, OSError, http.client.HTTPException) as error:
            retryable_error = error
        finally:
            if not succeeded:
                if output is not None:
                    output.close()
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if r2._is_cancelled():
            raise _DownloadCancelled()
        if attempt == DOWNLOAD_PART_ATTEMPTS:
            raise retryable_error
        delay = float(2 ** (attempt - 1))
        log(
            f"  ! {parsed_path} {range_header} attempt {attempt}/{DOWNLOAD_PART_ATTEMPTS} failed "
            f"({type(retryable_error).__name__}: {retryable_error}); retrying in {delay:.0f}s"
        )
        if not r2._retry_sleep(delay):
            if r2._is_cancelled():
                raise _DownloadCancelled()
            raise retryable_error
    raise RuntimeError("unreachable")


def _fetch_part(
    url: str,
    parsed_path: str,
    output: BinaryIO,
    write_lock: threading.Lock,
    request_headers: Callable[..., dict[str, str]],
    *,
    start: int,
    end: int,
    expected_size: int,
    cancel: threading.Event,
    parent_budget: _TimeBudget | None,
    part_timeout: float,
    part_idle_timeout: float,
    parent_cancels: tuple[threading.Event, ...] = (),
) -> None:
    from . import r2

    range_header = f"bytes={start}-{end}"
    expected_len = end - start + 1
    budget_token = r2._ACTIVE_BUDGET.set(parent_budget)
    cancel_token = r2._ACTIVE_CANCELS.set((*parent_cancels, cancel))
    try:
        for attempt in range(1, DOWNLOAD_PART_ATTEMPTS + 1):
            if r2._is_cancelled(cancel):
                raise _DownloadCancelled()
            retryable_error: BaseException | None = None
            try:
                with _RANGED_SLOTS.slot(cancel), r2.time_budget(part_timeout, per_request_timeout=part_idle_timeout):
                    conn = r2._connection(url, timeout=r2._effective_timeout(part_idle_timeout))
                    response: http.client.HTTPResponse | None = None
                    try:
                        conn.request("GET", parsed_path, headers=request_headers(attempt, range_header, fresh_timestamp=True))
                        response = conn.getresponse()
                        if response.status != 206:
                            raise r2.R2RequestError("GET", parsed_path, response.status, "Expected 206 Partial Content")
                        _validate_content_range(response.getheader("Content-Range"), start, end, expected_size, parsed_path)
                        _stream_range_into(
                            response, output, write_lock, start=start, expected_len=expected_len,
                            path=parsed_path, cancel=cancel,
                        )
                        return
                    finally:
                        _close_inside_slot(conn, response)
            except _DownloadCancelled:
                raise
            except r2.R2RequestError as error:
                if error.status not in r2._DOWNLOAD_RETRYABLE_STATUSES:
                    raise
                retryable_error = error
            except (r2._TransferMismatch, OSError, http.client.HTTPException) as error:
                retryable_error = error
            if r2._is_cancelled(cancel):
                raise _DownloadCancelled()
            if attempt == DOWNLOAD_PART_ATTEMPTS:
                raise retryable_error
            delay = float(2 ** (attempt - 1))
            log(
                f"  ! {parsed_path} {range_header} attempt {attempt}/{DOWNLOAD_PART_ATTEMPTS} failed "
                f"({type(retryable_error).__name__}: {retryable_error}); retrying in {delay:.0f}s"
            )
            if not r2._retry_sleep(delay, cancel=cancel):
                if r2._is_cancelled(cancel):
                    raise _DownloadCancelled()
                raise retryable_error
    finally:
        r2._ACTIVE_CANCELS.reset(cancel_token)
        r2._ACTIVE_BUDGET.reset(budget_token)


def _download_remaining_parts(
    url: str,
    parsed_path: str,
    output: BinaryIO,
    request_headers: Callable[..., dict[str, str]],
    *,
    expected_size: int,
    part_size: int,
    max_workers: int,
    parent_budget: _TimeBudget | None,
    part_timeout: float,
    part_idle_timeout: float,
    parent_cancels: tuple[threading.Event, ...] = (),
) -> None:
    offsets = range(part_size, expected_size, part_size)
    write_lock = threading.Lock()
    cancel = threading.Event()
    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(offsets)))
    try:
        futures = [
            pool.submit(
                _fetch_part, url, parsed_path, output, write_lock, request_headers,
                start=offset, end=min(offset + part_size - 1, expected_size - 1),
                expected_size=expected_size, cancel=cancel, parent_budget=parent_budget,
                part_timeout=part_timeout, part_idle_timeout=part_idle_timeout,
                parent_cancels=parent_cancels,
            )
            for offset in offsets
        ]
        for future in as_completed(futures):
            future.result()
    except BaseException:
        cancel.set()
        _RANGED_SLOTS.wake()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)


def download_file(
    url: str,
    file: Path,
    request_headers: Callable[..., dict[str, str]],
    *,
    expected_size: int,
    expected_sha256: str,
    part_size: int = DOWNLOAD_PART_SIZE,
    max_workers: int = DOWNLOAD_MAX_WORKERS,
    part_timeout: float = DOWNLOAD_PART_TIMEOUT,
    part_idle_timeout: float = DOWNLOAD_PART_IDLE_TIMEOUT,
) -> bool:
    """Download a large object via parallel 206 ranges.

    Returns False if chunk 0 received HTTP 200 or an active CDN cache-fill status so the caller can
    delegate directly to un-ranged single-GET outside the per-part time budget.
    """
    from . import r2

    if part_size <= 0 or max_workers <= 0:
        raise ValueError("Download part_size and max_workers must be positive")
    parsed_path = urlparse(url).path
    parent_budget = r2._ACTIVE_BUDGET.get()
    parent_cancels = r2._ACTIVE_CANCELS.get()
    for object_attempt in range(1, 4):
        if r2._is_cancelled():
            raise _DownloadCancelled()
        probe = _fetch_chunk_zero(
            url, parsed_path, file, request_headers,
            expected_size=expected_size, part_size=part_size, object_attempt=object_attempt,
            part_timeout=part_timeout, part_idle_timeout=part_idle_timeout,
        )
        if probe is None:
            return False
        output: BinaryIO | None = probe[0]
        temporary: Path | None = probe[1]
        try:
            _download_remaining_parts(
                url, parsed_path, output, request_headers,
                expected_size=expected_size, part_size=part_size, max_workers=max_workers,
                parent_budget=parent_budget, part_timeout=part_timeout, part_idle_timeout=part_idle_timeout,
                parent_cancels=parent_cancels,
            )
            output.close()
            output = None
            if r2._is_cancelled():
                raise _DownloadCancelled()
            if temporary.stat().st_size == expected_size and r2.file_sha256(str(temporary)) == expected_sha256:
                if r2._is_cancelled():
                    raise _DownloadCancelled()
                temporary.replace(file)
                temporary = None
                return True
        finally:
            if output is not None:
                output.close()
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        # Whole-object right-length corruption cannot be detected until assembly completes.
        if object_attempt == 3:
            raise r2._TransferMismatch(f"Artifact checksum mismatch: {parsed_path}")
        delay = float(2 ** (object_attempt - 1))
        log(f"  ! {parsed_path} whole-object checksum mismatch on attempt {object_attempt}/3; retrying in {delay:.0f}s")
        if not r2._retry_sleep(delay):
            if r2._is_cancelled():
                raise _DownloadCancelled()
            raise r2._TransferMismatch(f"Artifact checksum mismatch: {parsed_path}")
    return True


def _file_range(path: str, offset: int, size: int) -> Iterable[bytes]:
    with open(path, "rb") as handle:
        handle.seek(offset)
        while size:
            chunk = handle.read(min(size, 1024 * 1024))
            if not chunk:
                raise OSError(f"Upload source was truncated: {path}")
            size -= len(chunk)
            yield chunk


# Uploads leave runners whose network can drop for minutes (Blacksmith macOS, Dec 2026: every
# connect to R2 timed out after the build). Each socket wait is short so a dead link fails in
# seconds, each part retries with backoff, and a part that still fails is retried in a later round
# of the SAME multipart upload: parts already accepted are never sent again.
UPLOAD_MAX_WORKERS = 6
UPLOAD_SOCKET_TIMEOUT = 30.0
UPLOAD_PART_BUDGET = 600.0
UPLOAD_PART_ATTEMPTS = 4
UPLOAD_ROUND_PAUSES = (15.0, 30.0, 60.0)
_CONTROL_BUDGET = 120.0


class _PartsIncomplete(Exception):
    """Some parts exhausted their retries on transient errors; the upload stays open to resume."""

    def __init__(self, missing: list[int], cause: BaseException) -> None:
        super().__init__(f"{len(missing)} multipart part(s) failed: {type(cause).__name__}: {cause}")
        self.missing, self.cause = missing, cause


def _is_transient(error: BaseException) -> bool:
    from . import r2

    if isinstance(error, r2.R2RequestError):
        return error.status in r2._DOWNLOAD_RETRYABLE_STATUSES
    return isinstance(error, (OSError, http.client.HTTPException))


def _put_part(url: str, upload_id: str, path: str, creds: dict[str, str], number: int, offset: int, length: int) -> str:
    """PUT one part with bounded retries; returns its ETag."""
    from . import r2

    digest = hashlib.sha256()
    for chunk in _file_range(path, offset, length):
        digest.update(chunk)
    part_url = url + "?" + r2.canonical_query({"partNumber": str(number), "uploadId": upload_id})
    for attempt in range(1, UPLOAD_PART_ATTEMPTS + 1):
        try:
            with r2.time_budget(UPLOAD_PART_BUDGET, per_request_timeout=UPLOAD_SOCKET_TIMEOUT):
                part = r2.signed_request(
                    "PUT", part_url, creds=creds, now=r2.amz_timestamp(),
                    body_iter_factory=lambda: _file_range(path, offset, length),
                    body_hash=digest.hexdigest(), content_length=length, tries=1,
                )
        except Exception as error:
            if not _is_transient(error) or attempt == UPLOAD_PART_ATTEMPTS:
                raise
            delay = float(2 ** attempt)
            log(f"  ! r2 part {number} attempt {attempt}/{UPLOAD_PART_ATTEMPTS} failed "
                f"({type(error).__name__}: {error}); retrying in {delay:.0f}s")
            r2.time.sleep(delay)
            continue
        etag = part.header("etag")
        if not etag:
            raise r2.R2RequestError("PUT", part_url, 502, "Missing part ETag")
        print(f"r2: uploaded part {number} ({length} bytes)", flush=True)
        return etag
    raise RuntimeError("unreachable")


def _put_parts(
    url: str, upload_id: str, path: str, size: int, creds: dict[str, str], part_size: int, etags: dict[int, str],
) -> None:
    """Upload every part not yet in ``etags``; a transient failure leaves the rest recorded."""
    missing = [n for n in range(1, (size + part_size - 1) // part_size + 1) if n not in etags]
    failed: list[int] = []
    cause: BaseException | None = None
    with ThreadPoolExecutor(max_workers=min(UPLOAD_MAX_WORKERS, len(missing))) as pool:
        futures = {
            pool.submit(_put_part, url, upload_id, path, creds, n, (n - 1) * part_size,
                        min(part_size, size - (n - 1) * part_size)): n
            for n in missing
        }
        for future in as_completed(futures):
            number = futures[future]
            try:
                etags[number] = future.result()
            except Exception as error:
                if not _is_transient(error):
                    for other in futures:
                        other.cancel()
                    raise
                failed.append(number)
                cause = error
    if failed:
        assert cause is not None
        raise _PartsIncomplete(sorted(failed), cause)


def _complete(upload_url: str, creds: dict[str, str], headers: dict[str, str], etags: dict[int, str]) -> None:
    from . import r2

    document = ET.Element("CompleteMultipartUpload")
    for number in sorted(etags):
        part = ET.SubElement(document, "Part")
        ET.SubElement(part, "PartNumber").text = str(number)
        ET.SubElement(part, "ETag").text = etags[number]
    body = ET.tostring(document, encoding="utf-8")
    conditions = {key: value for key, value in headers.items() if key.lower().startswith("if-")}
    try:
        with r2.time_budget(_CONTROL_BUDGET):
            response = r2.signed_request(
                "POST", upload_url, creds=creds, now=r2.amz_timestamp(),
                body=body, body_hash=hashlib.sha256(body).hexdigest(),
                content_length=len(body), content_type="application/xml",
                extra_headers=conditions, tries=1,
            )
    except (OSError, http.client.HTTPException) as error:
        # Completion may already have committed. A fresh conditional upload
        # either succeeds or reaches the caller's immutable digest check.
        raise r2.R2RequestError("POST", upload_url, 503, str(error)) from error
    # S3 can return an error XML document after sending HTTP 200 headers.
    result = ET.fromstring(response.text())  # noqa: S314 -- release tooling runs on CI's stdlib-only Python; parses our own R2 bucket's API response
    if result.tag.rsplit("}", 1)[-1] != "CompleteMultipartUploadResult":
        code = result.findtext("{*}Code")
        status = 503 if code in {"InternalError", "SlowDown", "ServiceUnavailable", "RequestTimeout"} else 400
        raise r2.R2RequestError("POST", upload_url, status, response.text())


def upload_file(
    url: str, path: str, size: int, creds: dict[str, str],
    content_type: str | None, headers: dict[str, str], part_size: int,
) -> None:
    from . import r2

    if not 5 * 1024 * 1024 <= part_size <= 5 * 1024**3:
        raise ValueError("Multipart parts must be between 5 MiB and 5 GiB")
    if (size + part_size - 1) // part_size > 10000:
        raise ValueError("Multipart upload exceeds 10,000 parts")
    with r2.time_budget(_CONTROL_BUDGET, per_request_timeout=UPLOAD_SOCKET_TIMEOUT):
        response = r2.signed_request(
            "POST", url + "?uploads=", creds=creds, now=r2.amz_timestamp(),
            content_length=0, content_type=content_type, extra_headers=headers,
        )
    upload_id = ET.fromstring(response.text()).findtext("{*}UploadId")  # noqa: S314 -- release tooling runs on CI's stdlib-only Python; parses our own R2 bucket's API response
    if not upload_id:
        raise r2.R2RequestError("POST", url, 502, "Missing multipart upload ID")
    upload_url = url + "?" + r2.canonical_query({"uploadId": upload_id})

    etags: dict[int, str] = {}
    try:
        for pause in (*UPLOAD_ROUND_PAUSES, None):
            try:
                # Each worker reopens its range on retries; no whole-artifact buffer.
                _put_parts(url, upload_id, path, size, creds, part_size, etags)
                break
            except _PartsIncomplete as incomplete:
                if pause is None:
                    raise incomplete.cause from incomplete
                log(f"  ! {incomplete}; {len(etags)} part(s) kept, resuming the same upload in {pause:.0f}s")
                r2.time.sleep(pause)
        _complete(upload_url, creds, headers, etags)
    except BaseException as error:
        try:
            with r2.time_budget(_CONTROL_BUDGET, per_request_timeout=UPLOAD_SOCKET_TIMEOUT):
                r2.signed_request("DELETE", upload_url, creds=creds, now=r2.amz_timestamp())
        except Exception as cleanup_error:
            error.add_note(f"Multipart abort failed: {cleanup_error}")
        raise
