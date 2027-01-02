"""Invariants of the opt-in local inference comparison harness.

Synthetic loopback servers only: no real model, no Apple hardware. These tests
prove the harness refuses unmatched comparisons, sends nothing without the
opt-in flag, and keeps every failed case in its results.
"""
from __future__ import annotations

import base64
import copy
import http.server
import json
import threading
import time
import uuid
from unittest.mock import Mock

import pytest

from evals.local_inference_compare import harness


PNG = b"\x89PNG\r\n\x1a\n"


def _sse(chunks):
    return "".join(f"data: {json.dumps({'choices': [{'delta': c}]})}\n\n" for c in chunks) + "data: [DONE]\n\n"


class _Server(http.server.ThreadingHTTPServer):
    def __init__(self, handler):
        super().__init__(("127.0.0.1", 0), handler)
        self.authorization: list[str] | None = None
        self.requests: list[tuple[str, bool]] = []


def _server(delay: float, tool_name: str, *, args: str = '{"city": "Paris"}', truncate_first: bool = False):
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _authorized(self):
            valid = self.headers.get_all("Authorization") == srv.authorization
            srv.requests.append((self.path, valid))
            if not valid:
                self.send_error(401)
            return valid

        def do_GET(self):  # /models readiness probe and llama.cpp-style /props context report
            if not self._authorized():
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"model_alias": "m", "default_generation_settings": {"n_ctx": 4096}}' if self.path == "/props"
                             else b'{"data": []}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not self._authorized():
                return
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

    srv = _Server(Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, hits


@pytest.fixture
def servers():
    fast, fast_hits = _server(0.0, "get_weather")
    slow, slow_hits = _server(0.15, "lookup_weather")  # wrong tool name: a failure to keep
    yield (fast, fast_hits), (slow, slow_hits)
    fast.shutdown()
    slow.shutdown()


# A direct child that owns a real loopback listener on a fixed port and relays to an in-process server:
# a restartable stand-in whose PID provably serves base_url, as a real server's would.
_RELAY = r"""
import socket, sys, threading
port, upstream = int(sys.argv[1]), int(sys.argv[2])
srv = socket.socket()
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", port))
srv.listen(16)
def pipe(a, b):
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    for s in (a, b):
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
def serve(client):
    try:
        up = socket.create_connection(("127.0.0.1", upstream))
    except OSError:
        return client.close()
    threading.Thread(target=pipe, args=(client, up), daemon=True).start()
    pipe(up, client)
while True:
    threading.Thread(target=serve, args=(srv.accept()[0],), daemon=True).start()
"""


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _child(*argv):
    """A direct child with its standard streams on /dev/null (not pytest's capture files)."""
    import subprocess
    import sys

    return subprocess.Popen([sys.executable, *argv], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def _relay(upstream: int, port: int | None = None):
    """Start a relay child on ``port`` (a free one by default) and wait until it listens."""
    import socket

    port = port or _free_port()
    child = _child("-c", _RELAY, str(port), str(upstream))
    for _ in range(500):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return child, port
        except OSError:
            threading.Event().wait(0.01)
    child.kill()
    child.wait()
    raise RuntimeError("relay child never listened")


def _sleeper():
    """A live direct child that serves nothing: what an unrelated PID in a PID file looks like."""
    return _child("-c", "import time; time.sleep(60)")


def _launching(pid_file, start, owned):
    """A fake restart command that launches a fresh test-owned direct child (``start()``), as a real
    one would, and writes its PID; ``owned`` collects the children for the test to reap."""
    def run(*a, **k):
        child = start()
        owned.append(child)
        pid_file.write_text(str(child.pid))
    return run


def _reap(children):
    for child in children:
        child.kill()
        child.wait()


def _spec(tmp_path, fast, slow):
    (tmp_path / "red.png").write_bytes(PNG + b"fake")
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
    (lambda s: s["runs"].update(cold=None), "1 cold"),
    (lambda s: s["runs"].update(cold="2"), "1 cold"),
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


@pytest.mark.parametrize("authenticated", [False, True])
def test_opt_in_run_keeps_failures_and_never_changes_defaults(tmp_path, servers, monkeypatch, capsys, authenticated):
    monkeypatch.setattr(harness, "host_info", lambda: dict(_LINUX_HOST))
    (fast, fast_hits), (slow, slow_hits) = servers
    path = tmp_path / "spec.json"
    spec = _spec(tmp_path, fast, slow)
    key = "synthetic-._~+/123=="
    monkeypatch.setenv("LOCAL_TEST_KEY", key)
    if authenticated:
        spec["backends"][1]["api_key_env"] = "LOCAL_TEST_KEY"
        fast.authorization = [f"Bearer {key}"]
    path.write_text(json.dumps(spec), encoding="utf-8")
    out = tmp_path / "results.json"

    # Without --run: valid plan, zero requests.
    assert harness.main(["run", str(path), "--out", str(out)]) == 2
    assert fast.requests == slow.requests == [] and not out.exists()

    assert harness.main(["run", str(path), "--run", "--out", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8-sig"))
    assert all(valid for srv in (fast, slow) for _, valid in srv.requests)
    assert {path for path, _ in fast.requests} == {"/props", "/v1/models", "/v1/chat/completions"}
    assert key not in json.dumps([results, spec, fast_hits, slow_hits]) + str(capsys.readouterr())
    assert "LOCAL_TEST_KEY" not in json.dumps(results)
    monkeypatch.delenv("LOCAL_TEST_KEY")
    assert results["backends"][1]["definition"] == harness.backend_definition(spec, spec["backends"][1])
    assert len(results["rows"]) == 2 * 2 * 3  # backends x cases x (1 cold pass + 2 warm)
    assert len(fast_hits) == len(slow_hits) == 6
    # Without restart_argv only each server's very first request is cold.
    assert [(r["case"], r["phase"]) for r in results["rows"] if r["backend"] == "mlx"][:2] == [
        ("see", "cold"), ("tool", "warmup")]
    assert fast_hits[0]["seed"] == 1 and fast_hits[0]["max_tokens"] == 64
    assert [b["context_tokens_reported"] for b in results["backends"]] == [[4096], [4096]]
    assert all(len(b["definition"]) == 16 and "restart_argv" not in b for b in results["backends"])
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


@pytest.mark.parametrize("reference, value", [
    (None, None), (4, None), ("", None), ("$KEY", None), ("1KEY", None), ("bad-name", None),
    ("KEY\n", None), ("KÉY", None), ("KEY", None), ("KEY", ""), ("KEY", "  "),
    ("KEY", "secret\r\nX-Hdr: injected"), ("KEY", "secret token"), ("KEY", "secret\x7f"), ("KEY", "sécret"),
])
def test_invalid_auth_refuses_entire_run_before_requests_or_restarts(tmp_path, servers, monkeypatch, reference, value):
    (fast, _), (slow, _) = servers
    spec = _spec(tmp_path, fast, slow)
    backend = spec["backends"][1]
    backend["api_key_env"] = reference
    monkeypatch.delenv("KEY", raising=False)
    if value is not None:
        monkeypatch.setenv("KEY", value)
    reason = "missing or empty" if not value else "bearer token"
    if reference != "KEY":
        reason = "environment variable name"
    with pytest.raises(harness.InvalidComparison, match=reason) as error:
        harness.run(spec, tmp_path)
    assert "secret" not in str(error.value) and "sécret" not in str(error.value)
    for b in spec["backends"]:
        b.update(restart_argv=["restart"], server_pid_file=str(tmp_path / b["name"]))
    monkeypatch.setattr(harness.subprocess, "run", lambda *a, **k: pytest.fail("started a restart"))
    with pytest.raises(harness.InvalidComparison, match="api_key_env"):
        harness.run(spec, tmp_path)
    with pytest.raises(harness.InvalidComparison, match="api_key_env"):
        harness._restart(backend, 5)
    with pytest.raises(harness.InvalidComparison, match="api_key_env"):
        harness.probe_context(backend, 5)
    with pytest.raises(harness.InvalidComparison, match="api_key_env"):
        harness.measure(spec, backend, harness.parse_case(spec["cases"][1], 1), {}, "warm", 5)
    assert fast.requests == slow.requests == []


@pytest.mark.parametrize("mutate, reason", [
    (lambda s: s["cases"][0].__setitem__("expect_any", [""]), "non-empty keywords"),
    (lambda s: s["cases"][0].__setitem__("expect_any", "square"), "non-empty list"),
    (lambda s: s["cases"][1].__setitem__("expect_args", []), "'expect_args' must be an object"),
    (lambda s: s["settings"].__setitem__("top_q", 1), "unsupported settings"),
    (lambda s: s["runs"].__setitem__("cold", 2), "restart_argv"),
    (lambda s: s["backends"][0].update(restart_argv=["true"], server_pid=123), "server_pid_file"),
    (lambda s: s["backends"][0].update(restart_argv=["true"]), "mixed cold protocols"),
    (lambda s: [b.update(restart_argv=["true"]) for b in s["backends"]], "server_pid_file"),
    (lambda s: s.__setitem__("baseline", "nope"), "baseline 'nope'"),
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


@pytest.mark.parametrize("reply, expected", [
    ("redirect", "redirect"), ("unauthorized", "401"), ("malformed", "ValueError"), ("tool", "expected"),
])
def test_authenticated_failures_never_echo_credentials(tmp_path, monkeypatch, capsys, reply, expected):
    key = "synthetic-echo-token"
    monkeypatch.setenv("LOCAL_TEST_KEY", key)

    class Echo(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            auth = self.headers["Authorization"]
            srv.requests.append((self.path, auth == f"Bearer {key}"))
            self.send_response({"redirect": 307, "unauthorized": 401}.get(reply, 200), auth)
            if reply == "redirect":
                self.send_header("Location", f"http://example.com/{auth}")
            self.end_headers()
            if reply == "malformed":
                self.wfile.write(f'data: {{"error": "{auth}"}}\n\n'.encode())
            if reply == "tool":
                self.wfile.write(_sse([{"tool_calls": [{"function": {"name": auth}}]}]).encode())

    with _Server(Echo) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            spec = _spec(tmp_path, srv, srv)
            backend = {**spec["backends"][0], "api_key_env": "LOCAL_TEST_KEY"}
            row = harness.measure(spec, backend, harness.parse_case(spec["cases"][1], 1), {}, "warm", 5)
        finally:
            srv.shutdown()
    assert srv.requests == [("/v1/chat/completions", True)]
    assert not row["ok"] and expected in row["error"]
    assert key not in str(row) + str(capsys.readouterr())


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
        row = harness.measure(spec, backend, case, {}, "warm", 5)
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
    fast.authorization = ["Bearer proxy-test"]
    monkeypatch.setenv("LOCAL_TEST_KEY", "proxy-test")
    backend = {"base_url": f"http://127.0.0.1:{fast.server_port}/v1", "model_id": "m", "api_key_env": "LOCAL_TEST_KEY"}
    assert harness.probe_context(backend, 5) == 4096
    assert fast.requests[-2:] == [("/props", True), ("/v1/models", True)]
    with pytest.raises(harness.InvalidComparison, match="loopback"):
        harness.probe_context({**backend, "base_url": "https://example.com/v1"}, 5)


def test_image_bytes_are_frozen_once_for_prompt_and_fingerprint(tmp_path):
    case = harness.Case(id="v", kind="vision", prompt="p", expect_any=("x",), image_path="i.png")
    (tmp_path / "i.png").write_bytes(PNG + b"one")
    images = harness.load_images([case], tmp_path)
    before = harness.cases_fingerprint([case], images)
    (tmp_path / "i.png").write_bytes(b"\xff\xd8\xff two")  # a later swap reaches neither prompt nor fingerprint
    assert harness.cases_fingerprint([case], images) == before
    url = harness._user_content(case, images)[1]["image_url"]["url"]
    assert url == "data:image/png;base64," + base64.b64encode(PNG + b"one").decode()
    swapped = harness.load_images([case], tmp_path)
    assert harness.cases_fingerprint([case], swapped) != before
    assert harness._user_content(case, swapped)[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    (tmp_path / "i.png").write_bytes(b"not an image")
    with pytest.raises(harness.InvalidComparison, match="not PNG"):
        harness.load_images([case], tmp_path)


def _results(host, rss=(100.0, 90.0), context=4096):
    rows = []
    for name, ttft, mem in (("base", 1.0, rss[0]), ("cand", 0.5, rss[1])):
        for phase, rep in (("cold", 0), ("warm", 0), ("warm", 1)):
            rows.append({"backend": name, "case": "c", "kind": "text", "phase": phase, "rep": rep, "ok": True,
                         "ttft_s": ttft, "total_s": ttft, "peak_rss_mb": mem, "error": None})
    return {"schema": harness.SCHEMA_VERSION, "run_id": uuid.uuid4().hex, "host": host, "baseline": "base", "cases_fingerprint": "f",
            "manifest": {"cases": ["c"], "runs": {"cold": 1, "warm": 2}},
            "matched": {"hardware": {"chip": "synthetic", "memory_gb": 16},
                        "model": {"family": "test", "quantization": "4bit"},
                        "settings": {"temperature": 0, "max_tokens": 64, "context_tokens": 4096}}, "rows": rows,
            "backends": [{"name": n, "model_id": "m", "definition": n, "cold_kind": "first_request",
                          "context_tokens_reported": [context]} for n in ("base", "cand")]}


def _cleared(results):
    return harness.verdict(results, harness.summarize(results))


def test_verdict_requires_full_evidence_on_apple_silicon():
    assert _cleared(_results(_APPLE_HOST))["candidate_cleared_bar"] == ["cand"]
    assert _cleared(_results(_LINUX_HOST))["candidate_cleared_bar"] == []
    unknown = _cleared(_results(_APPLE_HOST, rss=(None, None)))
    assert unknown["candidate_cleared_bar"] == [] and any("memory unknown" in n for n in unknown["notes"])
    ctx = _cleared(_results(_APPLE_HOST, context=None))
    assert ctx["candidate_cleared_bar"] == [] and any("context window" in n for n in ctx["notes"])


@pytest.mark.parametrize("index, change", [
    (-1, {"peak_rss_mb": None}),
    (3, {"ttft_s": None}),  # the candidate's cold first-token time is missing
    (4, {"ok": False, "ttft_s": None}),  # one failed candidate sample, even when the baseline also failed one
    (5, {"ttft_s": 0}),
    (5, {"total_s": -1.0}),
])
def test_missing_one_peak_or_failed_timings_cannot_win(index, change):
    results = _results(_APPLE_HOST)
    results["rows"][1]["ok"] = False if index == 4 else True
    results["rows"][index].update(change)
    assert not _cleared(results)["candidate_cleared_bar"]


@pytest.mark.parametrize("mutate, reason", [
    (lambda r: r.__setitem__("schema", 9), "schema"),
    (lambda r: r.pop("manifest"), "metadata"),
    (lambda r: r["matched"].pop("hardware"), "matched"),
    (lambda r: r["matched"].pop("model"), "matched"),
    (lambda r: r["matched"]["model"].update(family=[]), "matched"),
    (lambda r: r["matched"]["settings"].update(context_tokens=True), "matched"),
    (lambda r: r["backends"][0].pop("model_id"), "definitions"),
    (lambda r: r["backends"][0].update(context_tokens_reported=[4096.0]), "context reading"),
    (lambda r: r["rows"][-1].update(kind="vision"), "case kind"),
    (lambda r: r.update(host={**_LINUX_HOST, "apple_silicon": "false"}), "host"),
    (lambda r: r.update(host={**_LINUX_HOST, "apple_silicon": True}), "host"),
    (lambda r: r["manifest"]["runs"].update(warm=1), "manifest"),
    (lambda r: r["manifest"]["runs"].update(cold=2), "manifest"),
    (lambda r: r["rows"][-1].update(peak_rss_mb=-1), "measurement"),
    (lambda r: r["rows"][-1].update(ttft_s=float("inf")), "measurement"),
    (lambda r: r["rows"][-1].update(ok="false"), "measurement"),
    (lambda r: r["backends"][1].pop("definition"), "definitions"),
    (lambda r: r.__setitem__("rows", r["rows"][:-1]), "manifest"),  # one candidate sample missing
    (lambda r: r["rows"][-1].__setitem__("rep", 0), "manifest"),  # duplicated repetition
    (lambda r: r["rows"][-1].pop("rep"), "malformed"),
    (lambda r: r["backends"][1].__setitem__("cold_kind", "restarted"), "cold protocols"),
    (lambda r: r["backends"][1].__setitem__("context_tokens_reported", 4096), "context reading"),
    (lambda r: r["backends"][1].__setitem__("context_tokens_reported", [4096, 4096]), "context reading"),
])
def test_report_validates_even_a_single_file(mutate, reason):
    results = _results(_APPLE_HOST)
    mutate(results)
    with pytest.raises(harness.InvalidComparison, match=reason):
        harness.merge_results([results])


def test_model_context_belongs_to_selected_model(monkeypatch):
    import io

    replies = {}

    def reply(req, timeout):
        return io.BytesIO(json.dumps(replies[req.full_url.rsplit("/", 1)[1]]).encode())

    monkeypatch.setattr(harness, "_open", reply)
    backend = {"base_url": "http://localhost/v1", "model_id": "chosen"}
    props = {"default_generation_settings": {"n_ctx": 4096}}
    replies.update(props={**props, "model_path": "/m/other.gguf"},
                   models={"data": [{"id": "other", "context_length": 1024}, {"id": "chosen", "context_length": 4096}]})
    assert harness.probe_context(backend, 5) == 4096  # unrelated /props model ignored
    assert harness.probe_context({**backend, "model_id": "missing"}, 5) is None
    replies.update(props={**props, "model_alias": "chosen"}, models={"data": [{"id": "chosen", "meta": {"n_ctx": 4096}}]})
    assert harness.probe_context(backend, 5) == 4096  # /props names the model; nested meta is never searched
    replies.update(models={"data": [{"id": "chosen", "max_model_len": 8192}]})
    assert harness.probe_context(backend, 5) is None  # conflicting reports
    replies.update(props={}, models={"data": [{"id": "chosen", "meta": {"n_ctx": 4096}}]})
    assert harness.probe_context(backend, 5) is None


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
    c = _results(_APPLE_HOST)
    c["backends"][0]["definition"] = "other-url-or-restart"
    with pytest.raises(harness.InvalidComparison, match="'backends'"):
        harness.merge_results([a, c])
    assert len(harness.merge_results([a, _results(_APPLE_HOST)])["rows"]) == 12


def test_authenticated_readiness_still_checks_listener_ownership(tmp_path, servers, monkeypatch):
    (fast, _), _ = servers
    fast.authorization = ["Bearer restart-test"]
    monkeypatch.setenv("LOCAL_TEST_KEY", "restart-test")
    port, owned = _free_port(), []
    pid_file = tmp_path / "pid"
    backend = {"name": "b", "base_url": f"http://127.0.0.1:{port}/v1", "api_key_env": "LOCAL_TEST_KEY",
               "restart_argv": ["restart"], "server_pid_file": str(pid_file)}
    restart = Mock(side_effect=_launching(pid_file, lambda: _relay(fast.server_port, port)[0], owned))
    serves = Mock(side_effect=[False, True])  # a successful /models alone cannot certify readiness
    monkeypatch.setattr(harness.subprocess, "run", restart)
    monkeypatch.setattr(harness, "_serves", serves)
    try:
        ident = harness._restart(backend, 5)
        assert ident is not None and ident[0] == owned[0].pid
        assert restart.call_args.args == (["restart"],)
        assert fast.requests == [("/v1/models", True)] * 2
        assert serves.call_args.args == (owned[0].pid, backend["base_url"])
    finally:
        _reap(owned)


def test_readiness_survives_http_protocol_errors(tmp_path, monkeypatch):
    import http.client
    import io

    calls = []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise http.client.BadStatusLine("garbage")
        return io.BytesIO(b"{}")

    pid_file = tmp_path / "pid"
    srv, _ = _server(0.0, "x")
    port, owned = _free_port(), []  # the restart launches a direct child owning the listener its PID file names
    monkeypatch.setattr(harness, "_open", flaky)
    monkeypatch.setattr(harness.subprocess, "run",
                        _launching(pid_file, lambda: _relay(srv.server_port, port)[0], owned))
    monkeypatch.setattr(harness.time, "sleep", lambda s: None)
    try:
        backend = {"name": "b", "base_url": f"http://127.0.0.1:{port}/v1", "restart_argv": ["restart"],
                   "server_pid_file": str(pid_file)}
        ident = harness._restart(backend, 5)
        assert ident is not None and ident[0] == owned[0].pid and len(calls) == 2
    finally:
        _reap(owned)
        srv.shutdown()


@pytest.mark.parametrize("delta", [{"content": 5}, {"content": ["x"]},
                                   {"tool_calls": [{"function": {"name": 1}}]},
                                   {"tool_calls": [{"function": {"arguments": {"a": 1}}}]}])
def test_malformed_deltas_fail_before_timing(delta):
    lines = [f"data: {json.dumps({'choices': [{'delta': delta}]})}".encode(), b"data: [DONE]"]
    with pytest.raises(ValueError, match="malformed"):
        harness._read_stream(lines, time.perf_counter())


def test_tool_args_must_be_a_serialized_object_with_expected_keys():
    case = harness.Case(id="t", kind="tool", prompt="p", tool={"name": "f"}, expect_tool="f", expect_args={"k": None})
    assert harness.score(case, "", {0: {"name": "f", "arguments": '{"k": null}'}})[0] is True
    assert harness.score(case, "", {0: {"name": "f", "arguments": "{}"}})[0] is False  # key absent, not null
    empty = harness.Case(id="t", kind="tool", prompt="p", tool={"name": "f"}, expect_tool="f", expect_args={})
    assert harness.score(empty, "", {0: {"name": "f", "arguments": ""}}) == (False, "tool arguments were not valid JSON")


def test_duplicate_run_cannot_reweight_a_report():
    first = _results(_APPLE_HOST)
    with pytest.raises(harness.InvalidComparison, match="duplicate run"):
        harness.merge_results([first, _results(_APPLE_HOST), copy.deepcopy(first)])


def test_first_request_comparisons_require_distinct_servers(tmp_path, servers):
    import os

    (fast, fast_hits), (slow, slow_hits) = servers
    spec = _spec(tmp_path, fast, fast)
    with pytest.raises(harness.InvalidComparison, match="distinct"):
        harness.validate_spec(spec)
    spec = _spec(tmp_path, fast, slow)
    for backend in spec["backends"]:
        backend["server_pid"] = os.getpid()
    with pytest.raises(harness.InvalidComparison, match="distinct"):
        harness.run(spec, tmp_path)
    assert not fast_hits and not slow_hits


def test_first_request_mode_pins_pid_through_warm_rounds(tmp_path, servers, monkeypatch):
    import os

    (fast, _), (slow, _) = servers
    spec = _spec(tmp_path, fast, slow)
    path = tmp_path / "instance.pid"
    path.write_text(str(os.getpid()))
    spec["backends"][0]["server_pid_file"] = str(path)
    probe = harness.probe_context
    monkeypatch.setattr(harness, "_owned_pid", lambda b: None)

    def replace_after_probe(backend, timeout):
        value = probe(backend, timeout)
        path.write_text("0")
        return value

    monkeypatch.setattr(harness, "probe_context", replace_after_probe)
    results = harness.run(spec, tmp_path, timeout=3)
    warm = [r for r in results["rows"] if r["phase"] == "warm" and r["backend"] == spec["backends"][0]["name"]]
    assert warm and all(not r["ok"] and "instance" in r["error"] for r in warm)


@pytest.mark.parametrize("actual", [True, False])
def test_tool_json_types_are_distinct(actual):
    case = harness.Case(id="t", kind="tool", prompt="p", tool={"name": "f"}, expect_tool="f",
                        expect_args={"x": [{"value": int(actual)}]})
    args = json.dumps({"x": [{"value": actual}]})
    assert not harness.score(case, "", {0: {"name": "f", "arguments": args}})[0]


@pytest.mark.parametrize("latency, clears", [(0.9, True), (0.9001, False)])
def test_inclusive_speed_threshold(latency, clears):
    results = _results(_APPLE_HOST)
    for row in results["rows"]:
        if row["backend"] == "cand":
            row.update(ttft_s=latency, total_s=latency)
    assert bool(_cleared(results)["candidate_cleared_bar"]) is clears


def test_warm_rounds_rotate_backend_order(tmp_path, servers, monkeypatch):
    (fast, _), (slow, _) = servers
    order = []
    monkeypatch.setattr(harness, "measure", lambda spec, b, case, images, phase, timeout, rep=0:
                        order.append((phase, rep, b["name"])) or harness._row(b, case, phase, rep))
    monkeypatch.setattr(harness, "probe_context", lambda b, t: None)
    harness.run(_spec(tmp_path, fast, slow), tmp_path, timeout=5)
    firsts = [next(n for p, r, n in order if p == "warm" and r == rep) for rep in (0, 1)]
    assert firsts == ["llama-server", "mlx"]


def test_median_preserves_submillisecond_difference():
    results = _results(_APPLE_HOST)
    for row, value in zip(results["rows"], [0.1, 0.1, 0.1, 0.09, 0.09, 0.0901]):
        row.update(ttft_s=value, total_s=value)
    assert not _cleared(results)["candidate_cleared_bar"]


def test_ownership_after_deadline_is_not_readiness(tmp_path, monkeypatch):
    import io

    now = [0.0]
    path, owned = tmp_path / "pid", []
    monkeypatch.setattr(harness.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(harness.subprocess, "run", _launching(path, _sleeper, owned))
    monkeypatch.setattr(harness, "_open", lambda *a: io.BytesIO())

    def late(*args, **kwargs):
        now[0] = 6.0
        return True

    monkeypatch.setattr(harness, "_serves", late)
    try:
        with pytest.raises(TimeoutError):
            harness._restart({"name": "b", "base_url": "http://127.0.0.1:1/v1", "restart_argv": ["r"],
                              "server_pid_file": str(path)}, 5)
    finally:
        _reap(owned)


def test_restart_shares_one_timeout_budget(tmp_path, monkeypatch):
    now = [0.0]
    pid_file, owned = tmp_path / "pid", []
    monkeypatch.setattr(harness.time, "monotonic", lambda: now[0])
    launch = _launching(pid_file, _sleeper, owned)  # a fresh direct child, so readiness gets probed
    monkeypatch.setattr(harness.subprocess, "run", lambda *a, **k: (now.__setitem__(0, now[0] + 4.5), launch()))
    seen = []

    def never_ready(url, timeout):
        seen.append(timeout)
        now[0] += timeout
        raise OSError("down")

    monkeypatch.setattr(harness, "_open", never_ready)
    monkeypatch.setattr(harness.time, "sleep", lambda s: None)
    try:
        with pytest.raises(TimeoutError):
            harness._restart({"name": "b", "base_url": "http://127.0.0.1:1/v1", "restart_argv": ["r"],
                              "server_pid_file": str(pid_file)}, 5)
    finally:
        _reap(owned)
    assert seen == [0.5]  # only what the restart command left of the budget


def test_peak_rss_is_sampled_in_process_and_fails_closed(monkeypatch):
    import os

    calls = []
    monkeypatch.setattr(harness.subprocess, "run", lambda *a, **k: calls.append(a))
    with harness._PeakRss(os.getpid(), interval=0.01) as rss:
        time.sleep(0.05)  # health: allow HX013 -- let the sampler thread take readings
    assert rss.peak_mb and rss.peak_mb > 0 and calls == []
    with harness._PeakRss(2 ** 22 + 12345) as gone:  # no such process
        pass
    assert gone.peak_mb is None



def test_malformed_model_identity_does_not_certify_context():
    props = {"model_alias": ["m"], "default_generation_settings": {"n_ctx": 4096}}
    assert harness._context_reports("http://localhost/props", props, "m") == []


@pytest.mark.parametrize("bad", [
    {"delta": []}, {"delta": False}, {"delta": {"tool_calls": {}}},
    {"delta": {"tool_calls": [{"function": []}]}},
    {"delta": {}, "finish_reason": True}, {"delta": {}, "finish_reason": "bogus"},
])
def test_invalid_stream_fields_cannot_complete_an_answer(bad):
    answer = {"choices": [{"delta": {"content": "Paris"}}]}
    with pytest.raises(ValueError, match="malformed"):
        harness._read_stream(_stream(answer, {"choices": [bad]}), time.perf_counter())


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_partial_keyword_answer_is_not_evidence(reason):
    partial = {"choices": [{"delta": {"content": "Paris"}, "finish_reason": reason}]}
    with pytest.raises(harness.IncompleteStream, match=reason):
        harness._read_stream(_stream(partial), time.perf_counter())


def test_finished_answer_cannot_be_extended():
    end = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    late = {"choices": [{"delta": {"content": "Paris"}}]}
    with pytest.raises(ValueError, match="malformed"):
        harness._read_stream(_stream(end, late), time.perf_counter())


def test_empty_tool_delta_does_not_start_timer(monkeypatch):
    clock = [1.0]
    monkeypatch.setattr(harness.time, "perf_counter", lambda: clock[0])

    def stream():
        yield _stream({"choices": [{"delta": {"tool_calls": [{}]}}]})[0]
        clock[0] = 3.0
        call = {"function": {"name": "go", "arguments": "{}"}}
        yield from _stream({"choices": [{"delta": {"tool_calls": [call]}}]})

    assert harness._read_stream(stream(), 0.0)[0] == 3.0


def _stream(*chunks):
    return [f"data: {json.dumps(c)}".encode() for c in chunks] + [b"data: [DONE]"]


@pytest.mark.parametrize("trailer", [{"choices": [], "usage": {"total_tokens": 5}},
                                     {"choices": [], "timings": {"predicted_ms": 1.0}}])
def test_usage_or_timings_trailer_after_finish_keeps_the_answer(monkeypatch, trailer):
    import io

    answer = [{"choices": [{"delta": {"content": "Paris"}}]},
              {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
    monkeypatch.setattr(harness, "_open", lambda req, timeout: io.BytesIO(b"\n".join(_stream(*answer, trailer))))
    backend = {"name": "b", "base_url": "http://127.0.0.1:9/v1", "model_id": "m"}
    case = harness.Case(id="t", kind="text", prompt="p", expect_any=("paris",))
    row = harness.measure({"settings": {"temperature": 0, "max_tokens": 8}}, backend, case, {}, "warm", 5)
    assert row["ok"] is True and row["error"] is None and row["ttft_s"] is not None
    # Before the answer finished, an empty choices list is still malformed.
    with pytest.raises(ValueError, match="malformed"):
        harness._read_stream(_stream(answer[0], trailer, answer[1]), time.perf_counter())
    with pytest.raises(ValueError, match="malformed"):  # a finished stream does not excuse other junk
        harness._read_stream(_stream(*answer, {"choices": []}), time.perf_counter())


def test_restarted_run_turns_processes_over_and_warms_the_last_instance(tmp_path, servers, monkeypatch):
    import subprocess
    from pathlib import Path

    monkeypatch.setattr(harness, "host_info", lambda: dict(_APPLE_HOST))
    (fast, fast_hits), (slow, slow_hits) = servers
    spec = _spec(tmp_path, fast, slow)
    spec["runs"]["cold"] = 2
    children = {}
    history = {}
    relays = {}  # backend -> (fixed relay port the instances take in turn, in-process upstream port)

    def restart(argv, **kwargs):
        # Keep each server stand-in a direct child that owns base_url's listener; never signal a PID read from disk.
        _, name, path = argv
        if name in children:
            children[name].terminate()
            children[name].wait(timeout=5)
        child = _child("-c", _RELAY, *map(str, relays[name]))
        children[name] = child
        history.setdefault(name, []).append(child.pid)
        Path(path).write_text(str(child.pid))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(harness.subprocess, "run", restart)
    for b in spec["backends"]:
        path = str(tmp_path / f"{b['name']}.pid")
        relays[b["name"]] = (port := _free_port(), int(b["base_url"].rsplit(":", 1)[1].split("/")[0]))
        b.update(base_url=f"http://127.0.0.1:{port}/v1", restart_argv=["restart", b["name"], path],
                 server_pid_file=path)
    try:
        results = harness.run(spec, tmp_path, timeout=20)
    finally:
        for child in children.values():
            child.terminate()
            child.wait(timeout=5)
    for b in results["backends"]:
        assert b["cold_kind"] == "restarted"
        assert b["context_tokens_reported"] == [4096] * 4  # one reading per restarted instance
        pids = history[b["name"]]
        assert len(pids) == len(set(pids)) == 4
        rows = [r for r in results["rows"] if r["backend"] == b["name"]]
        assert [(r["phase"], r["case"], r["rep"]) for r in rows[:6]] == [
            ("cold", "see", 0), ("cold", "tool", 0), ("cold", "see", 1), ("cold", "tool", 1),
            ("warmup", "see", 0), ("warmup", "tool", 0)]
        assert all(r["peak_rss_mb"] for r in rows)  # each instance proved it owns base_url's listener
    assert len(fast_hits) == len(slow_hits) == 2 * 2 + 2 + 2 * 2
    merged = harness.merge_results([results])  # the restarted manifest validates
    summary = harness.summarize(merged)
    assert summary["mlx"]["complete"] and summary["mlx"]["cold_ttft_median_s"] is not None


def test_failed_restart_is_a_failed_cold_row_with_unverified_context(tmp_path, servers, monkeypatch):
    import sys

    monkeypatch.setattr(harness, "host_info", lambda: dict(_APPLE_HOST))
    (fast, _), (slow, _) = servers
    spec = _spec(tmp_path, fast, slow)
    for b in spec["backends"]:
        b.update(restart_argv=[sys.executable, "-c", "raise SystemExit(3)", "http://user:tok@secret.example/x",
                               "/srv/secret/model.gguf"],
                 server_pid_file=str(tmp_path / f"{b['name']}.pid"))
    results = harness.run(spec, tmp_path, timeout=5)
    cold = [r for r in results["rows"] if r["phase"] == "cold"]
    assert len(cold) == 4
    assert all(not r["ok"] and r["error"] == "restart failed: CalledProcessError (exit status 3)" for r in cold)
    persisted = json.dumps(results)
    assert not any(s in persisted for s in ("secret", "tok@", sys.executable, "SystemExit", str(tmp_path)))
    # No instance was ever certified: warm-up and warm rows fail closed instead of timing whatever answers.
    assert all(not r["ok"] and "certified" in r["error"] for r in results["rows"] if r["phase"] != "cold")
    assert all(b["cold_kind"] == "restarted" and b["context_tokens_reported"] == [None, None]
               for b in results["backends"])
    rep = harness.verdict(results, harness.summarize(harness.merge_results([results])))
    assert rep["candidate_cleared_bar"] == [] and any("insufficient" in n for n in rep["notes"])


@pytest.mark.parametrize("exc, persisted", [
    (harness.subprocess.CalledProcessError(-9, ["/srv/secret/bin", "http://secret.example"]),
     "restart failed: CalledProcessError (exit status -9)"),
    (harness.subprocess.TimeoutExpired(["/srv/secret/bin", "--url", "http://secret.example"], 5),
     "restart failed: TimeoutExpired"),
    (FileNotFoundError(2, "No such file", "/srv/secret/bin"), "restart failed: FileNotFoundError"),
    (TimeoutError("b did not come back after /srv/secret"), "restart failed: TimeoutError"),
])
def test_restart_failures_persist_type_and_exit_status_only(exc, persisted):
    assert harness._restart_failure(exc) == persisted


def test_restart_waits_for_a_new_process_and_for_the_old_one_to_go(tmp_path, monkeypatch):
    import io

    real_sleep = time.sleep
    pid_file, dead = tmp_path / "pid", 2 ** 22 + 12345
    pid_file.write_text(str(dead))
    seen = []
    polls = [0]
    owned = []

    def late_pid_file(*a, **k):  # the command returns before the PID file is updated
        pass

    srv, _ = _server(0.0, "x")
    port = _free_port()

    def sleep(_):  # the server the restart launched comes up, and only then names itself in the PID file
        polls[0] += 1
        if polls[0] == 3:
            owned.append(_relay(srv.server_port, port)[0])  # a direct child owning the listener
            pid_file.write_text(str(owned[-1].pid))

    monkeypatch.setattr(harness.subprocess, "run", late_pid_file)
    monkeypatch.setattr(harness.time, "sleep", sleep)
    monkeypatch.setattr(harness, "_open", lambda url, timeout: seen.append(pid_file.read_text()) or io.BytesIO(b"{}"))
    backend = {"name": "b", "base_url": f"http://127.0.0.1:{port}/v1", "restart_argv": ["r"],
               "server_pid_file": str(pid_file)}
    try:
        ident = harness._restart(backend, 5)
        relay = owned[0]
        assert ident is not None and ident == harness._identity(relay.pid) and ident[0] == relay.pid
        assert seen == [str(relay.pid)]  # /models was never taken as readiness for the old PID

        # A new PID while the old process still runs is not a restart: fail closed.
        pid_file.write_text(str(relay.pid))  # the old instance, still running
        monkeypatch.setattr(harness.subprocess, "run", _launching(pid_file, _sleeper, owned))
        monkeypatch.setattr(harness.time, "sleep", lambda s: real_sleep(0.01))  # health: allow HX013 -- real clock budget
        with pytest.raises(TimeoutError, match="new process"):
            harness._restart(backend, 0.2)
    finally:
        _reap(owned)
        srv.shutdown()


@pytest.mark.parametrize("before", ["missing", "dead", "same"])
def test_restart_rejects_a_stale_pid_naming_a_listener_that_predates_it(tmp_path, monkeypatch, before):
    # The old warm server keeps serving base_url. Whatever the PID file said before (nothing, a dead
    # PID, or that very listener), a command that writes the pre-existing listener's PID is no restart.
    real_sleep = time.sleep
    srv, _ = _server(0.0, "x")
    relay, port = _relay(srv.server_port)
    gone = _sleeper()
    gone.kill()
    gone.wait()
    pid_file = tmp_path / "pid"
    if before != "missing":
        pid_file.write_text(str(gone.pid if before == "dead" else relay.pid))
    backend = {"name": "b", "base_url": f"http://127.0.0.1:{port}/v1", "restart_argv": ["r"],
               "server_pid_file": str(pid_file)}
    monkeypatch.setattr(harness.subprocess, "run", lambda *a, **k: pid_file.write_text(str(relay.pid)))
    monkeypatch.setattr(harness.time, "sleep", lambda s: real_sleep(0.01))  # health: allow HX013 -- real clock budget
    try:
        assert harness._serves(relay.pid, backend["base_url"]) is True  # it would pass every other check
        with pytest.raises(TimeoutError, match="new process"):
            harness._restart(backend, 0.5)
    finally:
        relay.kill()
        relay.wait()
        srv.shutdown()


def test_readings_bound_to_a_restarted_instance_fail_closed_after_a_pid_switch(tmp_path):
    srv, _ = _server(0.0, "x")
    relay, port = _relay(srv.server_port)
    other = _sleeper()
    pid_file = tmp_path / "pid"
    pid_file.write_text(str(relay.pid))
    base = {"name": "b", "base_url": f"http://127.0.0.1:{port}/v1", "model_id": "m", "server_pid_file": str(pid_file)}
    case = harness.Case(id="t", kind="text", prompt="p", expect_any=("square",))
    spec = {"settings": {"temperature": 0, "max_tokens": 8}}
    try:
        ident = harness._identity(relay.pid)
        assert ident is not None
        bound = {**base, harness._INSTANCE: ident}
        row = harness.measure(spec, bound, case, {}, "warm", 5)
        assert row["ok"] and row["peak_rss_mb"] is not None
        assert harness.probe_context(bound, 5) == 4096
        # Same PID, other creation time: a reused PID is another instance.
        reused = {**base, harness._INSTANCE: (relay.pid, ident[1] - 1.0)}
        assert harness.measure(spec, reused, case, {}, "warm", 5)["ok"] is False
        assert harness.probe_context(reused, 5) is None
        # The PID file switched to another process: nothing more is attributed to the certified instance.
        pid_file.write_text(str(other.pid))
        row = harness.measure(spec, bound, case, {}, "warm", 5)
        assert not row["ok"] and row["peak_rss_mb"] is None and row["ttft_s"] is None and "certified" in row["error"]
        assert harness.probe_context(bound, 5) is None
        # Never certified (the restart failed): fail closed too.
        pid_file.write_text(str(relay.pid))
        assert harness.measure(spec, {**base, harness._INSTANCE: None}, case, {}, "warm", 5)["ok"] is False
        assert harness.probe_context({**base, harness._INSTANCE: None}, 5) is None
    finally:
        _reap([relay, other])
        srv.shutdown()


def test_a_pid_switch_mid_request_discards_the_row(tmp_path, monkeypatch):
    import io

    srv, _ = _server(0.0, "x")
    relay, port = _relay(srv.server_port)
    other = _sleeper()
    pid_file = tmp_path / "pid"
    pid_file.write_text(str(relay.pid))
    bound = {"name": "b", "base_url": f"http://127.0.0.1:{port}/v1", "model_id": "m",
             "server_pid_file": str(pid_file), harness._INSTANCE: harness._identity(relay.pid)}
    answer = b"\n".join(_stream({"choices": [{"delta": {"content": "square"}, "finish_reason": "stop"}]}))

    def switching(req, timeout):
        pid_file.write_text(str(other.pid))  # another process took over while the request ran
        return io.BytesIO(answer)

    monkeypatch.setattr(harness, "_open", switching)
    case = harness.Case(id="t", kind="text", prompt="p", expect_any=("square",))
    try:
        row = harness.measure({"settings": {"temperature": 0, "max_tokens": 8}}, bound, case, {}, "warm", 5)
        assert row["ok"] is False and row["peak_rss_mb"] is None and "changed" in row["error"]
    finally:
        _reap([relay, other])
        srv.shutdown()


def test_an_unrelated_live_pid_neither_certifies_a_cold_start_nor_lends_its_rss(tmp_path, monkeypatch):
    import io

    real_sleep = time.sleep
    srv, _ = _server(0.0, "x")
    relay, port = _relay(srv.server_port)  # the warm server keeps answering /models on base_url
    gone = _sleeper()  # a direct child: the old instance
    gone.kill()
    gone.wait()
    pid_file, owned = tmp_path / "pid", []
    pid_file.write_text(str(gone.pid))
    base_url = f"http://127.0.0.1:{port}/v1"
    try:
        # The old PID is gone and the PID file names a new live process created by the restart (an
        # unrelated sleeper, also a direct child), but that process serves nothing.
        monkeypatch.setattr(harness.subprocess, "run", _launching(pid_file, _sleeper, owned))
        monkeypatch.setattr(harness, "_open", lambda url, timeout: io.BytesIO(b"{}"))
        monkeypatch.setattr(harness.time, "sleep", lambda s: real_sleep(0.01))  # health: allow HX013 -- real clock budget
        with pytest.raises(TimeoutError, match="serving its base_url"):
            harness._restart({"name": "b", "base_url": base_url, "restart_argv": ["r"],
                              "server_pid_file": str(pid_file)}, 0.5)
        stranger = owned[0]
        assert harness._serves(stranger.pid, base_url) is False
        assert harness._serves(relay.pid, base_url) is True  # the listener's real owner
        assert harness._serves(relay.pid, f"http://localhost:{port}/v1") is True
        assert harness._serves(relay.pid, f"http://127.0.0.1:{_free_port()}/v1") is False  # nothing listens
        assert harness._serves(relay.pid, "http://192.0.2.1:1/v1") is False  # never probes off loopback
        assert harness._serves(gone.pid, base_url) is False
        monkeypatch.undo()
        case = harness.Case(id="t", kind="text", prompt="p", expect_any=("square",))
        spec = {"settings": {"temperature": 0, "max_tokens": 8}}
        for pid, has_rss in ((stranger.pid, False), (relay.pid, True)):
            row = harness.measure(spec, {"name": "b", "base_url": base_url, "model_id": "m", "server_pid": pid},
                                  case, {}, "warm", 5)
            assert row["ok"] and (row["peak_rss_mb"] is not None) is has_rss
    finally:
        _reap([relay, *owned])
        srv.shutdown()


def test_context_is_verified_on_every_restarted_instance(tmp_path, servers, monkeypatch):
    monkeypatch.setattr(harness, "host_info", lambda: dict(_APPLE_HOST))
    (fast, _), (slow, _) = servers
    spec = _spec(tmp_path, fast, slow)
    spec["runs"]["cold"] = 2
    for b in spec["backends"]:
        b.update(restart_argv=["r"], server_pid_file=str(tmp_path / f"{b['name']}.pid"))

    def fake_measure(spec, b, case, images, phase, timeout, rep=0):
        row = harness._row(b, case, phase, rep)
        t = 0.1 if b["name"] == "mlx" else 1.0
        row.update(ok=True, ttft_s=t, total_s=t, peak_rss_mb=10.0)
        return row

    monkeypatch.setattr(harness, "_restart", lambda b, t: (4242, 1.0))  # a certified (pid, created) identity
    monkeypatch.setattr(harness, "measure", fake_measure)

    def run_with(readings):
        it = {name: iter(v) for name, v in readings.items()}
        monkeypatch.setattr(harness, "probe_context", lambda b, t: next(it[b["name"]]))
        results = harness.merge_results([harness.run(spec, tmp_path, timeout=5)])
        return harness.verdict(results, harness.summarize(results))

    assert run_with({"llama-server": [4096] * 4, "mlx": [4096] * 4})["candidate_cleared_bar"] == ["mlx"]
    # The first instance came up with a smaller window; the last one matched.
    skewed = run_with({"llama-server": [4096] * 4, "mlx": [2048, 4096, 4096, 4096]})
    assert skewed["candidate_cleared_bar"] == [] and any("context window" in n for n in skewed["notes"])


def test_warmup_rows_count_toward_neither_median():
    results = _results(_APPLE_HOST)
    before = harness.summarize(results)
    for name in ("base", "cand"):
        results["rows"].append({"backend": name, "case": "c", "kind": "text", "phase": "warmup", "rep": 0,
                                "ok": True, "ttft_s": 99.0, "total_s": 99.0, "peak_rss_mb": 1.0, "error": None})
    after = harness.summarize(results)
    for name in ("base", "cand"):
        for key in ("cold_ttft_median_s", "warm_ttft_median_s"):
            assert after[name][key] == before[name][key]


def test_fast_wrong_answers_cannot_trade_one_kind_for_another():
    rows = []
    for name, good in (("base", "vision"), ("cand", "text")):
        for kind in ("text", "vision"):
            for phase, rep in (("cold", 0), ("warm", 0), ("warm", 1)):
                ok = kind == good
                t = 1.0 if ok else 0.1  # wrong answers come back fast
                rows.append({"backend": name, "case": kind, "kind": kind, "phase": phase, "rep": rep, "ok": ok,
                             "ttft_s": t, "total_s": t, "peak_rss_mb": 10.0, "error": None if ok else "miss"})
    results = {**_results(_APPLE_HOST), "rows": rows}
    summary = harness.summarize(results)
    assert summary["base"]["passed"] == summary["cand"]["passed"]
    assert harness.verdict(results, summary)["candidate_cleared_bar"] == []
