"""Zero-mock properties for #170560: a provider overflow commits the deterministic tool-result prune and resends
before it ever pays for a summary, when that prune alone brings the request under the threshold.

* **End to end** (real ``AIAgent``, real ``read_file``, real SQLite, a loopback chat-completions server): a turn of
  large sequential reads overflows the window; the resend carries the archived stubs and is answered with no
  summary request, every stored stub names a byte-exact archive of the rejected body, and the turn completes. When
  the transcript has nothing to prune, recovery still summarizes, and when the prune cannot bring the request under
  the threshold recovery summarizes and the stored rows are not rewritten by a prune first.
* **The prune itself** (``ContextCompressor.prune_for_overflow`` on a real compressor bound to a real store), over
  generated transcripts: it commits only what ``compress()`` plans to shorten, only when the caller's fit test
  accepts the archived rows, keeps every row's role and tool-call pairing, stores exactly what it returns, archives
  each shortened original byte for byte, and a second call on its own output commits nothing (so a second rejection
  of the same request reaches the summary pass).

No ``unittest.mock`` and no monkeypatching. The provider counts ``floor`` + bytes/4 of the request's messages and
answers without usage, so the agent sees only its rough estimate (the case that lets an overflowing request out).
"""

from __future__ import annotations

import json
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

_WINDOW, _THRESHOLD = 64_000, 48_000
_ENGINE_SETTINGS = settings(
    max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
_SUMMARY = "## Goal\nCount the rows.\n## Progress\nThe files were read.\n" + "detail " * 40


# -- a scripted provider on loopback --------------------------------------------------------------------------


@dataclass
class Provider:
    """Chat completions. The prompt is ``floor`` + bytes/4 of the messages; above ``window`` it is rejected with the
    context-length 400. A main request (tools present) is answered with the next ``read_file`` call from ``paths``,
    then with a plain reply. The summariser's request gets a fixed summary. No usage is returned."""

    floor: int
    window: int = _WINDOW
    paths: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)  # "summary" / "overflow" / "reply", in arrival order
    bodies: list[list[dict[str, Any]]] = field(default_factory=list)  # each main request's messages
    statuses: list[int] = field(default_factory=list)  # each main request's answer status, aligned with bodies

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                if "messages" not in body:
                    self.send_error(404)
                    return
                code, payload = provider._answer(body)
                if code == 200 and body.get("stream") is True:
                    self._stream(payload)
                    return
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream(self, payload: dict) -> None:
                choice = payload["choices"][0]
                delta = dict(choice["message"])
                if delta.get("tool_calls"):
                    delta["tool_calls"] = [{**call, "index": i} for i, call in enumerate(delta["tool_calls"])]
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for chunk in (
                    {"id": "m", "object": "chat.completion.chunk", "model": "m",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                    {"id": "m", "object": "chat.completion.chunk", "model": "m",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
                ):
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def _answer(self, body: dict) -> tuple[int, dict]:
        text = json.dumps(body["messages"]).lower()
        with self._lock:
            if "tools" not in body and "summarization agent creating a context checkpoint" in text:
                self.events.append("summary")
                message: dict[str, Any] = {"role": "assistant", "content": _SUMMARY}
            else:
                if "tools" in body:
                    self.bodies.append(body["messages"])
                over = self.floor + len(json.dumps(body["messages"])) // 4 > self.window
                if "tools" in body:
                    self.statuses.append(400 if over else 200)
                if over:
                    self.events.append("overflow")
                    return 400, {"error": {
                        "message": f"This model's maximum context length is {self.window} tokens. "
                                   "However, your messages resulted in more tokens.",
                        "type": "invalid_request_error", "code": "context_length_exceeded"}}
                self.events.append("reply")
                message = {"role": "assistant", "content": "done"}
                if self.paths and "tools" in body:
                    message = {"role": "assistant", "content": None, "tool_calls": [{
                        "id": f"call_{len(self.bodies)}", "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": self.paths.pop(0)})}}]}
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        return 200, {"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "m"),
                     "choices": [{"index": 0, "message": message, "finish_reason": finish}]}

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def provider_factory() -> Iterator[Any]:
    made: list[Provider] = []

    def make(**kwargs: Any) -> Provider:
        made.append(Provider(**kwargs))
        return made[-1]

    yield make
    for p in made:
        p.close()


def _store(home: Path, sid: str, history: tuple[tuple[str, str], ...] | list[tuple[str, str]] = ()) -> tuple[Any, list[dict]]:
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=home / "state"), eager=True)
    db.sessions.create(NewSession(session_id=sid, source="cli"))
    for role, content in history:
        db.messages.append(sid, NewMessage(role=role, content=content))
    return db, [m.as_openai_message() for m in db.messages.read_conversation(sid)]


def _agent(provider: Provider, db: Any, sid: str, *, max_iterations: int) -> Any:
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url=provider.base_url, provider="custom", model="loopback-model",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["file"],
        max_iterations=max_iterations, session_id=sid, persistence=db,
    )
    agent.compression_enabled = True
    agent.context_compressor.prepared_compaction = None  # summaries inline, in one order
    agent.context_compressor.context_length = _WINDOW
    agent.context_compressor.threshold_tokens = _THRESHOLD
    return agent


def _files(home: Path, sizes: list[int]) -> list[str]:
    paths = []
    for k, chars in enumerate(sizes):
        path = home / f"bulk_{k}.txt"
        path.write_text("\n".join(f"file {k} row {i:05d} " + "y" * 50 for i in range(max(1, chars // 68))))
        paths.append(str(path))
    return paths


def _stored(db: Any, sid: str) -> list[dict]:
    return [m.as_openai_message() for m in db.messages.read_conversation(sid)]


def _archive_paths(text: str) -> list[Path]:
    from tools.results import ARCHIVE_POINTER_SEP

    if ARCHIVE_POINTER_SEP not in text:
        return []
    return [Path(text.rsplit(ARCHIVE_POINTER_SEP, 1)[1].strip()).expanduser()]


# -- end to end ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("reads", "chars"), [(5, 28_000), (6, 30_000)])
def test_overflow_resends_the_pruned_turn_without_a_summary(tmp_path: Path, provider_factory: Any, reads: int,
                                                             chars: int) -> None:
    """The issue's geometry: each read stays inline, the rough estimate stays under the threshold, and the
    provider's count crosses the window on the request that carries the last read. The reads outside the
    protected tail (at most the newest two) free far more than the gap from the window to the threshold."""
    per_read = chars // 4 + 100
    # Request k carries k-1 reads: the last request (all reads) overflows, the one before still fits.
    provider = provider_factory(floor=_WINDOW - per_read * reads + per_read // 2, paths=_files(tmp_path, [chars] * reads))
    db, history = _store(tmp_path, "s", [("user", "hello"), ("assistant", "hi")])
    agent = _agent(provider, db, "s", max_iterations=reads + 4)
    try:
        result = agent.run_conversation("read every file and count the rows", conversation_history=history)
        events = provider.events
        assert provider.statuses.count(400) == 1, events
        assert "summary" not in events, events
        assert result.get("completed") and not result.get("compression_exhausted"), result.get("final_response")
        first = provider.statuses.index(400)
        assert provider.statuses[first + 1] == 200  # the very next main request is the resend, and it is answered
        rejected, resent = provider.bodies[first], provider.bodies[first + 1]
        originals = {m["tool_call_id"]: m["content"] for m in rejected if m.get("role") == "tool"}
        assert len(originals) >= reads - 1  # the system prompt's bytes can move the crossing one read earlier
        assert len(json.dumps(resent)) < len(json.dumps(rejected)) // 2
        stored = {m["tool_call_id"]: m["content"] for m in _stored(db, "s") if m.get("role") == "tool"}
        assert set(originals) <= set(stored)
        archived = 0
        for call_id, body in originals.items():
            for path in _archive_paths(stored[call_id]):
                assert path.read_bytes() == body.encode()
                archived += 1
        assert archived >= len(originals) - 2, stored  # the newest reads may stay whole inside the protected tail
    finally:
        agent.close()
        db.close()


def test_overflow_with_nothing_to_prune_still_summarizes(tmp_path: Path, provider_factory: Any) -> None:
    """Negative control: a text-only history has no tool result to shorten, so recovery is the summary pass."""
    history = [("user" if i % 2 == 0 else "assistant", f"record {i} " + "x" * 6_000) for i in range(24)]
    provider = provider_factory(floor=_WINDOW - 30_000)
    db, rows = _store(tmp_path, "t", history)
    agent = _agent(provider, db, "t", max_iterations=3)
    try:
        result = agent.run_conversation("continue", conversation_history=rows)
        events = provider.events
        assert "overflow" in events and "summary" in events[events.index("overflow"):], events
        assert result.get("completed"), result.get("final_response")
    finally:
        agent.close()
        db.close()


def test_overflow_the_prune_cannot_fix_summarizes_without_rewriting_first(tmp_path: Path, provider_factory: Any) -> None:
    """Negative control: the reads are prunable, but their stubs cannot free the gap from the window to the
    threshold. The summary pass runs straight after the rejection; no prune-only resend is tried first."""
    # Three ~7k-token reads: the newest stays in the protected tail, and the two older stubs free ~14k tokens,
    # enough for the provider's count but short of the 16k gap from the window to the threshold.
    reads, chars = 3, 28_000
    per_read = chars // 4 + 100
    provider = provider_factory(floor=_WINDOW - per_read * reads + per_read // 2, paths=_files(tmp_path, [chars] * reads))
    db, rows = _store(tmp_path, "u", [("user", "hello"), ("assistant", "hi")])
    agent = _agent(provider, db, "u", max_iterations=reads + 4)
    try:
        agent.run_conversation("read every file", conversation_history=rows)
        events = provider.events
        assert "overflow" in events, events
        assert events[events.index("overflow") + 1] == "summary", events
    finally:
        agent.close()
        db.close()


# -- the prune itself, on a real compressor and store ---------------------------------------------------------


@st.composite
def _transcripts(draw: Any) -> tuple[list[tuple[str, str]], int, int]:
    """A user turn of tool rounds (read_file / terminal, large or small bodies, optionally after older chat),
    plus the compressor's ``protect_last_n`` and a fit budget."""
    rows: list[tuple[str, str]] = []
    for i in range(draw(st.integers(0, 3))):
        rows.append(("user", f"earlier {i} " + "e" * draw(st.integers(10, 3_000))))
        rows.append(("assistant", f"answer {i}"))
    rows.append(("user", "work through the files"))
    for i in range(draw(st.integers(1, 7))):
        tool = draw(st.sampled_from(["read_file", "terminal"]))
        size = draw(st.sampled_from([200, 2_500, 12_000, 40_000]))
        rows.append(("call", tool))
        rows.append(("tool", f"{tool} {i} " + draw(st.sampled_from("abcxyz")) * size))
    return rows, draw(st.integers(1, 20)), draw(st.integers(0, 60_000))


def _seeded(home: Path, spec: list[tuple[str, str]]) -> tuple[Any, Any, list[dict]]:
    from agent.compaction.context_compressor import ContextCompressor
    from persistence.conversation.messages import ConversationRequest, NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=home / "state"), eager=True)
    db.sessions.create(NewSession(session_id="p", source="cli"))
    n = 0
    for kind, value in spec:
        if kind == "call":
            n += 1
            args = json.dumps({"path": f"f{n}.txt"} if value == "read_file" else {"command": f"cat f{n}.txt"})
            db.messages.append("p", NewMessage(role="assistant", content="", tool_calls=(
                {"id": f"c{n}", "type": "function", "function": {"name": value, "arguments": args}},)))
        elif kind == "tool":
            db.messages.append("p", NewMessage(role="tool", content=value, tool_call_id=f"c{n}"))
        else:
            db.messages.append("p", NewMessage(role=kind, content=value))
    engine = ContextCompressor(model="m", quiet_mode=True, config_context_length=_WINDOW)
    engine.bind_session_state(session_db=db, session_id="p", persistence=db)
    rows = [m.as_openai_message() for m in db.messages.read_conversation("p", ConversationRequest(include_row_ids=True))]
    return db, engine, rows


def _archives() -> set[Path]:
    from hermes_constants import get_hermes_home

    folder = Path(get_hermes_home()) / "cache" / "pruned"
    return set(folder.iterdir()) if folder.is_dir() else set()


def _fingerprint(rows: list[dict]) -> list[tuple]:
    return [(m.get("role"), m.get("tool_call_id"), json.dumps(m.get("tool_calls"), sort_keys=True)) for m in rows]


@_ENGINE_SETTINGS
@given(case=_transcripts())
def test_prune_for_overflow_commits_only_an_accepted_archived_subset_of_the_compress_plan(case: Any) -> None:
    from agent.model_metadata import estimate_messages_tokens_rough

    spec, protect_last_n, budget = case
    with tempfile.TemporaryDirectory(prefix="prune-overflow-") as tmp:
        db, engine, rows = _seeded(Path(tmp), spec)
        try:
            engine.protect_last_n = protect_last_n
            before_store, before_archives = _stored(db, "p"), _archives()
            seen: list[list[dict]] = []

            def accept(candidate: list[dict]) -> bool:
                seen.append(candidate)
                return estimate_messages_tokens_rough(candidate) <= budget

            planned = engine._plan_compaction_window(rows)[0]
            # The plan drops blank echoes; none are generated, so it stays index-aligned with the transcript.
            assert len(planned) == len(rows)
            plan_changed = {i for i, (m, p) in enumerate(zip(rows, planned)) if m.get("content") != p.get("content")}
            pruned, count = engine.prune_for_overflow(rows, accept=accept)

            event("committed" if count else "nothing committed")
            if not count:
                assert pruned is rows
                assert _stored(db, "p") == before_store
                assert _archives() == before_archives
                return
            # Committed: the fit test saw and accepted exactly these rows.
            assert seen and seen[-1] == pruned
            assert estimate_messages_tokens_rough(pruned) <= budget
            assert _fingerprint(pruned) == _fingerprint(rows)
            changed = [i for i, (o, p) in enumerate(zip(rows, pruned)) if o.get("content") != p.get("content")]
            assert changed and count <= len(changed)
            for i in changed:
                assert rows[i]["role"] == "tool" and i in plan_changed
                paths = _archive_paths(pruned[i]["content"])
                assert paths, pruned[i]["content"][:300]
                assert paths[0].read_bytes() == rows[i]["content"].encode()
            stored = _stored(db, "p")
            assert [m.get("content") for m in stored] == [m.get("content") for m in pruned]
            # A second rejection of the same request finds nothing new to commit.
            again, n = engine.prune_for_overflow(pruned, accept=lambda _rows: True)
            assert n == 0 and again is pruned
            assert _stored(db, "p") == stored
        finally:
            db.close()


@_ENGINE_SETTINGS
@given(case=_transcripts())
def test_a_refused_fit_writes_nothing(case: Any) -> None:
    spec, protect_last_n, _ = case
    with tempfile.TemporaryDirectory(prefix="prune-refused-") as tmp:
        db, engine, rows = _seeded(Path(tmp), spec)
        try:
            engine.protect_last_n = protect_last_n
            before, archives = _stored(db, "p"), _archives()
            pruned, count = engine.prune_for_overflow(rows, accept=lambda _rows: False)
            assert count == 0 and pruned is rows
            assert _stored(db, "p") == before
            assert _archives() == archives
        finally:
            db.close()
