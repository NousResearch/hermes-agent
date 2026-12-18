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


def _server(delay: float, tool_name: str):
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):  # /models readiness probe
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            hits.append(body)
            time.sleep(delay)  # health: allow HX013 -- the server latency difference is the behaviour under test
            if body.get("tools"):
                chunks = [{"tool_calls": [{"index": 0, "function": {"name": tool_name, "arguments": '{"city": "Paris"}'}}]}]
            else:
                chunks = [{"content": "a red "}, {"content": "square"}]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(_sse(chunks).encode())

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


def test_opt_in_run_keeps_failures_and_never_changes_defaults(tmp_path, servers):
    (fast, fast_hits), (slow, slow_hits) = servers
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(_spec(tmp_path, fast, slow)), encoding="utf-8")
    out = tmp_path / "results.json"

    # Without --run: valid plan, zero requests.
    assert harness.main(["run", str(path), "--out", str(out)]) == 2
    assert fast_hits == [] and slow_hits == [] and not out.exists()

    assert harness.main(["run", str(path), "--run", "--out", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8-sig"))
    assert len(results["rows"]) == 2 * 2 * 3  # backends x cases x (1 cold + 2 warm)
    assert len(fast_hits) == len(slow_hits) == 6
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
