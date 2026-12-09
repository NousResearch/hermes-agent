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
    parsed = {n: threading.Event() for n in (1, 2, 3, 4)}
    parsed[4].set()
    worker = timings_report._job_cache_entries

    def worker_then_mark(job_id, *args):
        entries = worker(job_id, *args)
        parsed[job_id].set()
        return entries

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            job_id = _job_id(self.path)
            try:
                all_in_flight.wait()
            except threading.BrokenBarrierError:
                self.send_response(404)
                self.end_headers()
                return
            parsed[job_id + 1].wait(timeout=5)
            body = _cache_log(job_id)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server, thread = _serve(Handler)
    monkeypatch.setattr(timings_report, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(timings_report, "_job_cache_entries", worker_then_mark)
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


def test_cache_collection_filters_jobs_and_keeps_other_logs_on_failure(monkeypatch, capsys) -> None:
    requests = []
    waits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            job_id = self.path.split("/jobs/")[1].split("/")[0]
            requests.append(job_id)
            first = requests.count(job_id) == 1
            if job_id == "3" and first:
                return  # Close before sending headers: a real transport error.
            status = 404 if job_id == "2" else 503 if job_id == "4" and first else 200
            self.send_response(status)
            if status == 503:
                self.send_header("Retry-After", "120")
            self.end_headers()
            if status == 200:
                self.wfile.write(_cache_log(job_id))

    def job(n, name, conclusion="success"):
        return {"job_id": n, "name": name, "workflow_name": "W",
                "conclusion": conclusion, "steps": [], "html_url": ""}

    server, thread = _serve(Handler)
    monkeypatch.setattr(timings_report, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(timings_report.time, "sleep", waits.append)
    try:
        jobs = [job(1, "first"), job(2, "unavailable"), job(3, "transport recovery"),
                job(4, "rate-limit recovery"), job(1, "duplicate"),
                job(5, "skipped", "skipped"), job(None, "missing ID")]
        data = timings_report._collect_cache_data(jobs, "fixture/cache", "fixture-token")
    finally:
        _stop(server, thread)
    assert sorted(requests) == ["1", "2", "3", "3", "4", "4"]
    assert sorted(waits) == [1.0, 1.0]
    assert [entry["job"] for entry in data["entries"]] == [
        "W / first", "W / transport recovery", "W / rate-limit recovery",
    ]
    assert data["unavailable_jobs"] == ["W / unavailable"]
    assert "Cache data unavailable for W / unavailable: job log HTTP 404" in capsys.readouterr().err.splitlines()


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


def test_job_log_retries_with_a_malformed_retry_after(monkeypatch) -> None:
    requests, transient = _flaky_log_server([503])

    class Handler(transient):
        def send_header(self, keyword, value):
            super().send_header(keyword, "²" if keyword == "Retry-After" else value)

    server, thread = _serve(Handler)
    monkeypatch.setattr(timings_report, "API_BASE", f"http://127.0.0.1:{server.server_port}")
    waits = []
    monkeypatch.setattr(timings_report.time, "sleep", waits.append)
    try:
        assert timings_report._job_log(1, "fixture/cache", "fixture-token") == "log"
    finally:
        _stop(server, thread)
    assert len(requests) == 2
    assert waits == [1.0]
