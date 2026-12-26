"""/review second: a frozen packet, explicit consent, one read-only call on the named route.

Real git repository, real loopback OpenAI-compatible server, real provider resolution through the
profile's ``providers:`` config, driven through the shared ``/review`` seam every surface calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.review_engine import format_dispatch_note, start_review

REPLY = {
    "verdict": "Incomplete: a trailing dash survives.",
    "second_fix": "Add .strip('-').",
    "agreements": [{"point": "Match runs, not single characters.", "evidence": ["D10", "P"]}],
    "disagreements": [{"point": "Trailing separators", "primary": "Collapsing is enough.",
                       "second": "'Hi!' ends in '-'.", "evidence": ["T2", "D404"]}],
    "cheapest_check": {"command": "python -c \"import slug; print(slug.slugify('Hi!'))\"", "why": "'hi-' vs 'hi'",
                       "evidence": ["T2"]},
}


@pytest.mark.parametrize(("record", "identity", "result"), [
    ("test_x (pkg.Test.test_x) ... ok", "pkg.Test.test_x", "OK"),
    ("tests/test_x.py::test_f[a b] PASSED [100%]", "tests/test_x.py::test_f[a b]", "PASSED"),
    ("FAILED tests/test_x.py::test_f[a b] - AssertionError", "test_f[a b]", "FAILED"),
])
def test_evidence_preserves_complete_runner_identity(record, identity, result):
    from agent.second_opinion import _test_evidence

    messages = [{"role": "tool", "name": "terminal", "content": record}]
    assert _test_evidence(identity, messages).result == result
    assert not _test_evidence(identity[:-1], messages).ran


def test_search_output_cannot_invent_or_replace_a_test_run(tmp_path):
    from agent.second_opinion import _test_evidence

    source = tmp_path / "test_slug.py"
    source.write_text('assert "FAILED test_slug.py::test_collapse"\n# test_unrun FAILED\n', encoding="utf-8")
    hits = subprocess.check_output(
        ["git", "grep", "--no-index", "-n", "FAILED", "--", source.name], cwd=tmp_path, encoding="utf-8"
    )
    run = {"role": "tool", "name": "terminal", "content": "test_slug.py::test_collapse PASSED [100%]"}
    search = {"role": "tool", "name": "terminal", "content": hits}
    assert not _test_evidence("test_unrun", [search]).ran
    assert _test_evidence("test_collapse", [run, search]).result == "PASSED"
    assert not _test_evidence("test_unrun", [{**run, "content": "FAILED test_slug.py::test_other - test_unrun"}]).ran
    assert _test_evidence("test_x", [{**run, "content": "test_x (pkg.Test.test_x) ... ok"}]).result == "OK"
    assert _test_evidence("TestX", [{**run, "content": "--- FAIL: TestX (0.01s)"}]).result == "FAIL"


@pytest.fixture
def route(tmp_path, monkeypatch):
    """A loopback route named ``reviewprov`` plus the request bodies it received."""
    seen: list[dict] = []
    status: list[int] = []  # queued HTTP statuses for the next requests (default 200)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            code = status.pop(0) if status else 200
            body = json.dumps({"id": "r", "object": "chat.completion", "model": "review-model", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": json.dumps(REPLY)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}} if code == 200 else {
                "error": {"code": 402, "message": "This request requires more credits, or fewer max_tokens. "
                          "You requested up to 3000 tokens, but can only afford 1200."}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text(
        "providers:\n  reviewprov:\n"
        f"    base_url: http://127.0.0.1:{server.server_port}/v1\n    api_key: sk-loopback\n    default_model: review-model\n",
        encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "slug.py").write_text("import re\n\n\ndef slugify(s):\n    s = s.lower()\n    return re.sub(r'[^a-z0-9]', '-', s)\n",
                                  encoding="utf-8")
    subprocess.run([*git, "add", "slug.py"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "slug"], check=True)
    (repo / "slug.py").write_text((repo / "slug.py").read_text().replace("9]'", "9]+'"), encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("TERMINAL_CWD", str(repo))
    yield SimpleNamespace(seen=seen, status=status, repo=repo)
    server.shutdown()


PARENT = SimpleNamespace(provider="mainprov", model="main-model", ephemeral_system_prompt="")


def _call(call_id: str, name: str, args: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


MESSAGES = [
    {"role": "user", "content": "fix slugify"},
    _call("c1", "terminal", {"command": "pytest test_slug.py"}),
    {"role": "tool", "tool_call_id": "c1", "content": json.dumps(
        {"output": "FAILED test_slug.py::test_collapse - assert 'a--b' == 'a-b'\n1 failed", "exit_code": 1})},
    # Reading or searching the tests mentions their names but runs nothing, and must not displace the real result.
    _call("c2", "read_file", {"path": "test_slug.py"}),
    {"role": "tool", "tool_call_id": "c2", "content": "def test_collapse(): pass\ndef test_trailing(): pass  # PASSED"},
    _call("c3", "search_files", {"pattern": "test_trailing"}),
    {"role": "tool", "tool_call_id": "c3", "content": "test_slug.py:2: def test_trailing(): ... PASSED"},
    # A real run of OTHER tests: a longer name that starts with test_trailing, and a skipped test.
    _call("c4", "terminal", {"command": "pytest -v test_slug.py -k 'space or unicode'"}),
    {"role": "tool", "tool_call_id": "c4", "content": json.dumps({"output": (
        "test_slug.py::test_trailing_space PASSED [50%]\ntest_slug.py::test_unicode SKIPPED (no icu) [100%]"),
        "exit_code": 0})},
    {"role": "assistant", "content": "Changed the regex to [^a-z0-9]+; test_collapse passes."},
]
ARG = ("second reviewprov:review-model --test test_collapse --test test_trailing --test test_unicode "
       "--constraint 'keep the signature'")


def _review(arg: str) -> str:
    return format_dispatch_note(start_review(PARENT, MESSAGES, arg), arg)


def test_nothing_is_sent_without_consent_and_the_report_links_evidence(route):
    declined = _review(ARG)
    capped = _review(ARG + " --max-cost 0.01 --yes")  # loopback route has no known price
    assert route.seen == [], "a declined or over-budget second opinion must not reach the route"
    packet_id = declined.split("--packet ")[1].split()[0]
    assert f"--packet {packet_id}" in capped

    report = _review(ARG + " --yes")
    assert len(route.seen) == 1
    request = route.seen[0]
    assert request["model"] == "review-model" and "tools" not in request  # the named route, no tools at all
    assert request["max_tokens"] == 3000  # the output ceiling the cost estimate assumed reaches the route
    packet_text = request["messages"][-1]["content"]
    assert hashlib.sha256(packet_text.encode()).hexdigest().startswith(packet_id)
    assert "[T1] test test_collapse: FAILED in a command" in packet_text  # the run, not the later read
    # A read, a search hit and a run of test_trailing_space are not runs of test_trailing.
    assert "[T2] test test_trailing: NOT RUN" in packet_text
    assert "[T3] test test_unicode: SKIPPED" in packet_text and "not executed" in packet_text
    assert "D10 `+    return re.sub(r'[^a-z0-9]+', '-', s)`" in report  # each claim shows the line it cites
    assert "test_trailing, test_unicode" in report.split("Not executed in this session")[1]
    assert "D404" in report.split("Unlinked citations")[1]
    assert "primary stays mainprov:main-model" in report
    assert "Same model" not in report
    assert (PARENT.provider, PARENT.model) == ("mainprov", "main-model")


def test_a_frozen_packet_is_resent_byte_for_byte_after_the_tree_moves(route):
    packet_id = _review(ARG).split("--packet ")[1].split()[0]
    (route.repo / "slug.py").write_text("def slugify(s):\n    return s\n", encoding="utf-8")
    _review(f"second reviewprov:review-model --packet {packet_id} --yes")
    _review(f"second reviewprov:other-model --packet {packet_id} --yes")
    stored = Path(os.environ["HERMES_HOME"]) / "cache" / "second_opinion" / f"{packet_id}.json"
    written = stored.stat().st_mtime_ns
    same = _review(f"second reviewprov:main-model --packet {packet_id} --yes")
    first, second, third = (r["messages"][-1]["content"] for r in route.seen)
    assert first == second == third and "[^a-z0-9]+" in first
    assert [r["model"] for r in route.seen] == ["review-model", "other-model", "main-model"]
    assert "Same model as the route that wrote the proposal (mainprov:main-model)" in same
    assert stored.stat().st_mtime_ns == written, "a loaded packet is never written back"

    stored.write_text(stored.read_text().replace("[^a-z0-9]+", "[^a-z]+"), encoding="utf-8")
    with pytest.raises(ValueError, match=packet_id):
        _review(f"second reviewprov:review-model --packet {packet_id} --yes")
    assert len(route.seen) == 3


def test_routes_and_workspaces_that_cannot_honour_the_packet_are_refused_before_any_call(route, monkeypatch):
    # An agent CLI provider (ACP over stdio) installed the way a user installs one: a profile plugin.
    plugin = Path(os.environ["HERMES_HOME"]) / "plugins" / "model-providers" / "probeacp"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='probeacp', auth_type='external_process', process_command='probeacp'))\n",
        encoding="utf-8")
    for name in ("probeacp", "ProbeACP", "PROBEACP"):  # the resolver lower-cases provider names
        with pytest.raises(ValueError, match="workspace access"):
            _review(f"second {name}:any-model --yes")
    for name in ("auto", "Auto", "moa"):  # a selection policy, not one concrete route
        with pytest.raises(ValueError, match="concrete"):
            _review(f"second {name}:any-model --yes")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    with pytest.raises(ValueError, match="docker"):
        _review(ARG + " --yes")
    assert route.seen == []


def test_a_credit_limited_rejection_is_one_request_and_is_shown(route):
    route.status.append(402)  # OpenRouter-style: the shared aux path would re-send with a smaller cap
    with pytest.raises(Exception, match="can only afford"):
        _review(ARG + " --yes")
    assert len(route.seen) == 1 and route.seen[0]["max_tokens"] == 3000
