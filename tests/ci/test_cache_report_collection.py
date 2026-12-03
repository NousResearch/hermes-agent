"""Cache-report log collection: the token stays off redirects; logs download concurrently, in job
order, with one retry."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

from scripts.ci import timings_report


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join()


def test_log_redirect_does_not_forward_api_token(monkeypatch) -> None:
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append((self.path, self.headers.get("Authorization")))
            redirect = self.path.endswith("/logs")
            self.send_response(302 if redirect else 200)
            if redirect:
                self.send_header("Location", "/blob")
            self.end_headers()
            self.wfile.write(b"log")

    server, thread = _serve(Handler)
    monkeypatch.setattr(timings_report, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    try:
        assert timings_report._job_log(1, "fixture/cache", "fixture-token") == "log"
    finally:
        _stop(server, thread)
    assert requests == [
        ("/repos/fixture/cache/actions/jobs/1/logs", "Bearer fixture-token"),
        ("/blob", None),
    ]


def _cache_log(job_id: int) -> bytes:
    return (f"##[group]Run actions/cache@fixture\n##[endgroup]\nCache hit for: key-{job_id}\n"
            f"Cache restored from key: key-{job_id}\n").encode()


def _job_id(path: str) -> int:
    return int(path.split("/jobs/")[1].split("/")[0])


def test_job_logs_download_concurrently_and_report_in_job_order(monkeypatch) -> None:
    """The report runs in the required gate job: one log download after another held the merge
    check open for ~10 s. Each log here is only served once all three are requested at once, and
    they finish in reverse job order, so a report built in completion order would be reordered
    (and stop being byte-stable against the main-push baseline)."""
    all_in_flight = threading.Barrier(3, timeout=5)
    replied = {n: threading.Event() for n in (1, 2, 3, 4)}
    replied[4].set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            job_id = _job_id(self.path)
            try:
                all_in_flight.wait()
            except threading.BrokenBarrierError:
                self.send_response(404)
                self.end_headers()
                return
            replied[job_id + 1].wait(timeout=5)
            body = _cache_log(job_id)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            replied[job_id].set()

    server, thread = _serve(Handler)
    monkeypatch.setattr(timings_report, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    jobs = [{"job_id": n, "workflow_name": "W", "name": f"job {n}", "status": "completed",
             "conclusion": "success", "steps": [], "html_url": f"https://example.invalid/{n}"}
            for n in (1, 2, 3)]
    try:
        data = timings_report._collect_cache_data(jobs + [jobs[0]], "fixture/cache", "fixture-token")
    finally:
        _stop(server, thread)
    assert data["unavailable_jobs"] == []
    assert [(e["job_id"], e["job"], e["identity"]) for e in data["entries"]] == [
        (n, f"W / job {n}", "actions/cache #1") for n in (1, 2, 3)]


def _flaky_log_server(statuses: list[int]):
    """Answer the n-th request with statuses[n] (an immediate Retry-After: 0), then serve the log."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            status = statuses[len(requests) - 1] if len(requests) <= len(statuses) else 200
            self.send_response(status)
            self.send_header("Retry-After", "0")
            self.end_headers()
            if status == 200:
                self.wfile.write(b"log")

    return requests, Handler


def test_job_log_retries_a_transient_failure_once(monkeypatch) -> None:
    """Concurrent downloads can hit a rate-limit or 5xx blip together; one retry keeps the log."""
    requests, handler = _flaky_log_server([403])
    server, thread = _serve(handler)
    monkeypatch.setattr(timings_report, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    try:
        assert timings_report._job_log(1, "fixture/cache", "fixture-token") == "log"
    finally:
        _stop(server, thread)
    assert len(requests) == 2


def test_job_log_gives_up_after_one_retry(monkeypatch) -> None:
    """A persistent failure must not hold the required gate open: two attempts, then unavailable."""
    requests, handler = _flaky_log_server([503, 503, 503])
    server, thread = _serve(handler)
    monkeypatch.setattr(timings_report, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    try:
        with pytest.raises(OSError, match="job log HTTP 503"):
            timings_report._job_log(1, "fixture/cache", "fixture-token")
    finally:
        _stop(server, thread)
    assert len(requests) == 2
