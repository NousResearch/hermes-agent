"""Invariants of the opt-in local inference comparison harness.

Synthetic loopback servers only: no real model, no Apple hardware. These tests
prove the harness refuses unmatched comparisons, sends nothing without the
opt-in flag, and keeps every failed case in its results.
"""
from __future__ import annotations

import copy
import http.server
import json
import threading
import time

import pytest

from evals.local_inference_compare import harness


def _sse(chunks):
    return "".join(f"data: {json.dumps({'choices': [{'delta': c}]})}\n\n" for c in chunks) + "data: [DONE]\n\n"


def _server(delay: float, tool_name: str, *, args: str = '{"city": "Paris"}', truncate_first: bool = False):
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):  # /models readiness probe and llama.cpp-style /props context report
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"default_generation_settings": {"n_ctx": 4096}}' if self.path == "/props"
                             else b'{"data": []}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            hits.append(body)
            time.sleep(delay)  # health: allow HX013 -- the server latency difference is the behaviour under test
            if body.get("tools"):
                chunks = [{"tool_calls": [{"index": 0, "function": {"name": tool_name, "arguments": args}}]}]
            else:
                chunks = [{"content": "a red "}, {"content": "square"}]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            payload = _sse(chunks)
            if truncate_first and len(hits) == 1:
                payload = payload.split("data: [DONE]")[0]  # drop the completion marker, then close
            self.wfile.write(payload.encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, hits


@pytest.fixture
def servers():
    fast, fast_hits = _server(0.0, "get_weather")
    slow, slow_hits = _server(0.15, "lookup_weather")  # wrong tool name: a failure to keep
    yield (fast, fast_hits), (slow, slow_hits)
    fast.shutdown()
    slow.shutdown()


def _spec(tmp_path, fast, slow):
    (tmp_path / "red.png").write_bytes(b"\x89PNG fake")
    return {
        "hardware": {"chip": "synthetic", "memory_gb": 16},
        "model": {"family": "test-vl", "quantization": "4bit"},
        "settings": {"temperature": 0, "max_tokens": 64, "context_tokens": 4096, "seed": 1},
        "backends": [
            {"name": "llama-server", "base_url": f"http://127.0.0.1:{slow.server_port}/v1", "model_id": "m"},
            {"name": "mlx", "base_url": f"http://127.0.0.1:{fast.server_port}/v1", "model_id": "m"},
        ],
        "cases": [
            {"id": "see", "kind": "vision", "prompt": "What shape?", "image_path": "red.png", "expect_any": ["square"]},
            {"id": "tool", "kind": "tool", "prompt": "Weather in Paris?", "expect_tool": "get_weather",
             "expect_args": {"city": "Paris"}, "tool": {"name": "get_weather", "parameters": {"type": "object"}}},
        ],
        "runs": {"cold": 1, "warm": 2},
    }


@pytest.mark.parametrize("mutate, reason", [
    (lambda s: s["backends"][1].__setitem__("model", {"family": "test-vl", "quantization": "8bit"}), "differ on 'model'"),
    (lambda s: s["backends"][1].__setitem__("settings", {**s["settings"], "temperature": 0.7}), "differ on 'settings'"),
    (lambda s: s["backends"][1].__setitem__("hardware", {"chip": "other", "memory_gb": 16}), "differ on 'hardware'"),
    (lambda s: s["backends"][0].__setitem__("base_url", "https://api.example.com/v1"), "loopback"),
    (lambda s: s["runs"].__setitem__("warm", 1), "2 warm"),
    (lambda s: s["backends"].pop(), "two backends"),
])
def test_unmatched_specs_are_refused_and_nothing_is_sent(tmp_path, servers, mutate, reason):
    (fast, fast_hits), (slow, slow_hits) = servers
    spec = _spec(tmp_path, fast, slow)
    mutate(spec)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(harness.InvalidComparison, match=reason):
        harness.validate_spec(spec)
    assert harness.main(["run", str(path), "--run", "--out", str(tmp_path / "r.json")]) == 3
    assert fast_hits == [] and slow_hits == []


_LINUX_HOST = {"system": "linux", "arch": "amd64", "cpu": "synthetic", "ram_bytes": 1, "host_id": "h1",
               "apple_silicon": False}
_APPLE_HOST = {**_LINUX_HOST, "system": "darwin", "arch": "arm64", "host_id": "mac1", "apple_silicon": True}


def test_opt_in_run_keeps_failures_and_never_changes_defaults(tmp_path, servers, monkeypatch):
    monkeypatch.setattr(harness, "host_info", lambda: dict(_LINUX_HOST))
    (fast, fast_hits), (slow, slow_hits) = servers
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(_spec(tmp_path, fast, slow)), encoding="utf-8")
    out = tmp_path / "results.json"

    # Without --run: valid plan, zero requests.
    assert harness.main(["run", str(path), "--out", str(out)]) == 2
    assert fast_hits == [] and slow_hits == [] and not out.exists()

    assert harness.main(["run", str(path), "--run", "--out", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8-sig"))
    assert len(results["rows"]) == 2 * 2 * 3  # backends x cases x (1 cold pass + 2 warm)
    assert len(fast_hits) == len(slow_hits) == 6
    # Without restart_argv only each server's very first request is cold.
    assert [(r["case"], r["phase"]) for r in results["rows"] if r["backend"] == "mlx"][:2] == [
        ("see", "cold"), ("tool", "warmup")]
    assert fast_hits[0]["seed"] == 1 and fast_hits[0]["max_tokens"] == 64
    assert {b["context_tokens_reported"] for b in results["backends"]} == {4096}
    assert fast_hits[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    rep = harness.report([str(out)])
    slow_fail = rep["summary"]["llama-server"]["failures"]
    assert [f["case"] for f in slow_fail] == ["tool"] * 3
    assert "expected 'get_weather'" in slow_fail[0]["error"]
    assert rep["summary"]["mlx"]["pass_by_kind"] == {"vision": "3/3", "tool": "3/3"}
    assert rep["summary"]["mlx"]["warm_ttft_median_s"] < rep["summary"]["llama-server"]["warm_ttft_median_s"]
    assert rep["verdict"]["keep_defaults"] is True
    # Synthetic Linux run: no Apple conclusion even though "mlx" is faster here.
    assert rep["verdict"]["candidate_cleared_bar"] == []
    assert any("Apple silicon" in n for n in rep["verdict"]["notes"])

    # A second results file measured with a different quantization cannot be merged in.
    other = copy.deepcopy(results)
    other["matched"]["model"]["quantization"] = "8bit"
    (tmp_path / "other.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(harness.InvalidComparison, match="'matched'"):
        harness.report([str(out), str(tmp_path / "other.json")])


@pytest.mark.parametrize("mutate, reason", [
    (lambda s: s["cases"][0].__setitem__("expect_any", [""]), "non-empty keywords"),
    (lambda s: s["cases"][0].__setitem__("expect_any", "square"), "non-empty list"),
    (lambda s: s["cases"][1].__setitem__("expect_args", []), "'expect_args' must be an object"),
    (lambda s: s["settings"].__setitem__("top_q", 1), "unsupported settings"),
    (lambda s: s["runs"].__setitem__("cold", 2), "restart_argv"),
    (lambda s: s["backends"][0].update(restart_argv=["true"], server_pid=123), "server_pid_file"),
])
def test_malformed_specs_are_refused(tmp_path, servers, mutate, reason):
    (fast, _), (slow, _) = servers
    spec = _spec(tmp_path, fast, slow)
    mutate(spec)
    with pytest.raises(harness.InvalidComparison, match=reason):
        harness.validate_spec(spec)


def test_bad_tool_args_and_truncated_stream_are_failed_rows_not_lost_runs(tmp_path):
    bad, bad_hits = _server(0.0, "get_weather", args="[]", truncate_first=True)
    good, _ = _server(0.0, "get_weather")
    try:
        spec = _spec(tmp_path, good, bad)
        results = harness.run(spec, tmp_path, timeout=5)
    finally:
        bad.shutdown()
        good.shutdown()
    rows = [r for r in results["rows"] if r["backend"] == "llama-server"]
    assert len(rows) == 6 and len(bad_hits) == 6  # later measurements still ran
    assert "IncompleteStream" in rows[0]["error"]  # keyword arrived, but no [DONE]: not a pass
    assert all("expected an object" in r["error"] for r in rows if r["case"] == "tool")


def test_redirects_off_loopback_are_refused(tmp_path):
    class Redirect(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            self.send_response(307)
            self.send_header("Location", "http://example.com/v1/chat/completions")
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        backend = {"name": "r", "base_url": f"http://127.0.0.1:{srv.server_port}/v1", "model_id": "m"}
        spec = _spec(tmp_path, srv, srv)
        case = harness.parse_case(spec["cases"][1], 1)
        row = harness.measure(spec, backend, case, tmp_path, "warm", 5)
    finally:
        srv.shutdown()
    assert row["ok"] is False and "redirect" in row["error"]


def test_environment_proxies_are_ignored(servers, monkeypatch):
    (fast, _), _ = servers
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")  # a dead proxy: using it would fail
    for var in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(var, raising=False)
    with harness._open(f"http://127.0.0.1:{fast.server_port}/props", 5) as resp:
        assert json.loads(resp.read())["default_generation_settings"]["n_ctx"] == 4096


def test_image_bytes_change_the_case_fingerprint(tmp_path):
    case = harness.Case(id="v", kind="vision", prompt="p", expect_any=("x",), image_path="i.png")
    (tmp_path / "i.png").write_bytes(b"one")
    before = harness.cases_fingerprint([case], tmp_path)
    (tmp_path / "i.png").write_bytes(b"two")
    assert harness.cases_fingerprint([case], tmp_path) != before


def _results(host, rss=(100.0, 90.0), context=4096):
    rows = []
    for name, ttft, mem in (("base", 1.0, rss[0]), ("cand", 0.5, rss[1])):
        for phase in ("cold", "warm", "warm"):
            rows.append({"backend": name, "case": "c", "kind": "text", "phase": phase, "ok": True,
                         "ttft_s": ttft, "total_s": ttft, "peak_rss_mb": mem, "error": None})
    return {"schema": harness.SCHEMA_VERSION, "host": host, "baseline": "base", "cases_fingerprint": "f",
            "matched": {"settings": {"context_tokens": 4096}}, "rows": rows,
            "backends": [{"name": n, "model_id": "m", "cold_kind": "first_request", "context_tokens_reported": context}
                         for n in ("base", "cand")]}


def _cleared(results):
    return harness.verdict(results, harness.summarize(results))


def test_verdict_requires_full_evidence_on_apple_silicon():
    assert _cleared(_results(_APPLE_HOST))["candidate_cleared_bar"] == ["cand"]
    assert _cleared(_results(_LINUX_HOST))["candidate_cleared_bar"] == []
    unknown = _cleared(_results(_APPLE_HOST, rss=(None, None)))
    assert unknown["candidate_cleared_bar"] == [] and any("memory unknown" in n for n in unknown["notes"])
    ctx = _cleared(_results(_APPLE_HOST, context=None))
    assert ctx["candidate_cleared_bar"] == [] and any("context window" in n for n in ctx["notes"])


def test_missing_one_peak_or_failed_timings_cannot_win():
    results = _results(_APPLE_HOST)
    results["rows"][-1]["peak_rss_mb"] = None
    assert not _cleared(results)["candidate_cleared_bar"]
    results = _results(_APPLE_HOST)
    for row in results["rows"]:
        row["ok"] = False
    assert not _cleared(results)["candidate_cleared_bar"]


def test_model_context_belongs_to_selected_model(monkeypatch):
    import io

    def reply(url, timeout):
        data = [{"id": "other", "n_ctx": 1024}, {"id": "chosen", "n_ctx": 4096}]
        return io.BytesIO(json.dumps({"data": data} if url.endswith("/models") else {}).encode())

    monkeypatch.setattr(harness, "_open", reply)
    backend = {"base_url": "http://localhost/v1", "model_id": "chosen"}
    assert harness.probe_context(backend, 5) == 4096
    assert harness.probe_context({**backend, "model_id": "missing"}, 5) is None


@pytest.mark.parametrize("url", ["file://localhost/x", "ftp://localhost", "http://[", "http://localhost:bad"])
def test_only_valid_local_http_endpoints(url):
    assert not harness._is_loopback(url)


def test_merge_refuses_other_hosts_and_backend_definitions():
    a = _results(_APPLE_HOST)
    with pytest.raises(harness.InvalidComparison, match="different hosts"):
        harness.merge_results([a, _results({**_APPLE_HOST, "host_id": "mac2"})])
    b = _results(_APPLE_HOST)
    b["backends"][1]["model_id"] = "other"
    with pytest.raises(harness.InvalidComparison, match="'backends'"):
        harness.merge_results([a, b])
    assert len(harness.merge_results([a, _results(_APPLE_HOST)])["rows"]) == 12


def test_restart_follows_pid_file(tmp_path):
    pid_file = tmp_path / "pid"
    pid_file.write_text("4242\n", encoding="utf-8")
    assert harness._current_pid({"server_pid_file": str(pid_file), "server_pid": 1}) == 4242
    pid_file.write_text("4343", encoding="utf-8")
    assert harness._current_pid({"server_pid_file": str(pid_file)}) == 4343
    assert harness._current_pid({"server_pid_file": str(tmp_path / "missing")}) is None


def test_host_info_uses_hermes_platform(monkeypatch):
    monkeypatch.setattr(harness.host_facts, "os_family", lambda: "darwin")
    monkeypatch.setattr(harness.host_facts, "native_arch", lambda: "arm64")
    monkeypatch.setattr(harness.host_facts, "cpu_model", lambda: "Apple M3")
    monkeypatch.setattr(harness.host_facts, "ram_total_bytes", lambda: 1 << 34)
    info = harness.host_info()
    assert info["apple_silicon"] is True and info["host_id"]
