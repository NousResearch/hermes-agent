"""Behavior-contract tests for stripping MiniMax Anthropic stream-boundary markers (#181624).

Covers live SSE streaming (single- and split-chunk), get_final_message(), AnthropicStreamAccumulator,
non-streaming AnthropicTransport.normalize_response() (including anthropic_content_blocks replay),
auxiliary create_anthropic_message(), and a two-turn AIAgent + state.db end-to-end replay check.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import anthropic
import httpx
import pytest
from hypothesis import given, settings, strategies as st

from agent.anthropic_adapter import create_anthropic_message, normalize_stream_usage
from agent.relay_llm import AnthropicStreamAccumulator
from agent.transports import get_transport
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

RAW_MARKER = "\x1b[e~["
DEGRADED_MARKER = "[e~["


def _sse_payload(
    chunks: list[str],
    *,
    initial_text: str = "",
    include_block_stop: bool = True,
    msg_id: str = "msg_1",
) -> bytes:
    frames: list[dict] = [
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": "MiniMax-M3",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": initial_text}},
    ]
    for chunk in chunks:
        frames.append(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": chunk},
            }
        )
    if include_block_stop:
        frames.append({"type": "content_block_stop", "index": 0})
    frames.extend(
        [
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 10},
            },
            {"type": "message_stop"},
        ]
    )
    return "".join(f"event: {f['type']}\ndata: {json.dumps(f)}\n\n" for f in frames).encode("utf-8")


@contextmanager
def _mock_anthropic_server(responder):
    """Run a local 127.0.0.1 HTTP server dispatching POST bodies to *responder(path, body)*."""
    recorded: list[tuple[str, dict]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("content-length", "0")))
            body = json.loads(raw.decode("utf-8"))
            with lock:
                recorded.append((self.path, body))
                call_index = len(recorded) - 1
            content_type, payload = responder(self.path, body, call_index)
            self.send_response(200)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", recorded
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _last_user_text(body: dict) -> str:
    for msg in reversed(body.get("messages") or []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _stream_over_client(client: anthropic.Anthropic) -> tuple[list[str], str, str]:
    deltas: list[str] = []
    acc = AnthropicStreamAccumulator()
    with client.messages.stream(
        model="MiniMax-M3",
        max_tokens=32,
        messages=[{"role": "user", "content": "hi"}],
    ) as stream:
        stream = normalize_stream_usage(stream)
        for event in stream:
            acc.observe(event)
            if getattr(event, "type", None) == "content_block_delta":
                delta = getattr(event, "delta", None)
                if getattr(delta, "type", None) == "text_delta":
                    deltas.append(delta.text)
        final_msg = stream.get_final_message()
    final_text = "".join(b.text for b in final_msg.content if getattr(b, "type", None) == "text")
    acc_msg = acc.response(final_msg)
    acc_text = "".join(b.text for b in acc_msg.content if getattr(b, "type", None) == "text")
    return deltas, final_text, acc_text


def _run_normalized_sse(
    chunks: list[str],
    *,
    initial_text: str = "",
    include_block_stop: bool = True,
) -> tuple[list[str], str, str]:
    """Stream *chunks* through a real Anthropic SDK MessageStream wrapped by normalize_stream_usage."""
    payload = _sse_payload(chunks, initial_text=initial_text, include_block_stop=include_block_stop)

    with _mock_anthropic_server(lambda _p, _b, _i: ("text/event-stream", payload)) as (base_url, _):
        with httpx.Client(trust_env=False, timeout=15) as http_client:
            client = anthropic.Anthropic(
                api_key="dummy-key",
                base_url=base_url,
                max_retries=0,
                http_client=http_client,
            )
            return _stream_over_client(client)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        ([f"The release has three parts.{RAW_MARKER}"], "The release has three parts."),
        (["The release has three parts.\x1b[e", "~["], "The release has three parts."),
        (["Hello", "\x1b", "[", "e", "~", "[", " world"], "Hello world"),
        ([f"Done{RAW_MARKER}{RAW_MARKER}"], "Done"),
        ([f"The release has three parts.{DEGRADED_MARKER}"], "The release has three parts."),
        (["The release has three parts.[e", "~["], "The release has three parts."),
        (["Done^[[e", "~["], "Done"),
        (["Done[e~[", f"{RAW_MARKER}"], "Done"),
        ([RAW_MARKER], ""),
    ],
)
def test_stream_strips_boundary_markers_across_deltas_final_message_and_accumulator(chunks, expected):
    """Raw ESC[e~[ anywhere and trailing degraded [e~[ / ^[[e~[ are stripped consistently everywhere."""
    deltas, final_text, acc_text = _run_normalized_sse(chunks)

    assert all(d != "" for d in deltas), f"empty text_delta should be suppressed: {deltas!r}"
    assert "".join(deltas) == expected
    assert final_text == expected
    assert acc_text == expected


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["MiniMax emits [e~[ sometimes"], "MiniMax emits [e~[ sometimes"),
        (["MiniMax emits [e", "~[", " sometimes"], "MiniMax emits [e~[ sometimes"),
        (["Caret form ^[[e~[ in prose."], "Caret form ^[[e~[ in prose."),
        (["items["], "items["),
        (["flag[e"], "flag[e"),
        (["approx[e~"], "approx[e~"),
        (["caret^["], "caret^["),
        (["\x1b[32mgreen\x1b[0m"], "\x1b[32mgreen\x1b[0m"),
    ],
)
def test_stream_preserves_mid_text_markers_and_benign_trailing_prefixes(chunks, expected):
    """Mid-text prose mentioning [e~[ and benign trailing prefixes are flushed intact at block stop."""
    deltas, final_text, acc_text = _run_normalized_sse(chunks)

    assert "".join(deltas) == expected
    assert final_text == expected
    assert acc_text == expected


def test_stream_handles_initial_block_text_and_missing_content_block_stop():
    """Text in content_block_start and held benign tails without content_block_stop are both handled."""
    deltas, final_text, acc_text = _run_normalized_sse(
        ["~[", "items["],
        initial_text="Prefix\x1b[e",
        include_block_stop=False,
    )

    assert final_text == "Prefixitems["
    assert acc_text == "Prefixitems["
    assert "Prefix" not in deltas and "".join(deltas) == "items["


def test_stream_scrubber_is_partition_invariant():
    """Chunking the same SSE text differently must never change the resulting cleaned message."""
    active_payload = [b""]

    with _mock_anthropic_server(lambda _p, _b, _i: ("text/event-stream", active_payload[0])) as (base_url, _):
        with httpx.Client(trust_env=False, timeout=15) as http_client:
            client = anthropic.Anthropic(
                api_key="dummy-key",
                base_url=base_url,
                max_retries=0,
                http_client=http_client,
            )

            @settings(max_examples=50)
            @given(
                pieces=st.lists(
                    st.sampled_from(["\x1b", "[", "e", "~", "^", "a", " ", RAW_MARKER, DEGRADED_MARKER]),
                    min_size=1,
                    max_size=14,
                ),
                split_points=st.data(),
            )
            def _check(pieces, split_points):
                full_text = "".join(pieces)
                cuts = sorted(
                    set(
                        split_points.draw(
                            st.lists(st.integers(min_value=1, max_value=len(full_text)), max_size=6)
                        )
                    )
                )
                chunks: list[str] = []
                start = 0
                for cut in cuts:
                    if cut > start:
                        chunks.append(full_text[start:cut])
                        start = cut
                if start < len(full_text):
                    chunks.append(full_text[start:])

                active_payload[0] = _sse_payload([full_text])
                single_deltas, single_final, _ = _stream_over_client(client)
                active_payload[0] = _sse_payload(chunks)
                split_deltas, split_final, split_acc = _stream_over_client(client)

                assert split_final == single_final
                assert split_acc == single_final
                assert "".join(split_deltas) == "".join(single_deltas) == single_final
                assert RAW_MARKER not in split_final
                assert not split_final.endswith(DEGRADED_MARKER)

            _check()


def test_normalize_response_cleans_content_and_anthropic_content_blocks():
    """Non-streaming normalize_response strips markers from both content and signed replay blocks."""
    transport = get_transport("anthropic_messages")
    response = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(type="thinking", thinking="Plan.", signature="sig-1"),
            SimpleNamespace(type="text", text=f"Running lookup.{RAW_MARKER}"),
            SimpleNamespace(type="text", text=f"Keep [e~[ mid-text.{DEGRADED_MARKER}"),
            SimpleNamespace(type="text", text=RAW_MARKER),
            SimpleNamespace(type="tool_use", id="toolu_1", name="read_file", input={"path": "a.py"}),
        ],
    )

    normalized = transport.normalize_response(response)

    assert normalized.content == "Running lookup.\nKeep [e~[ mid-text."
    blocks = normalized.provider_data["anthropic_content_blocks"]
    text_blocks = [b for b in blocks if b["type"] == "text"]
    assert text_blocks == [
        {"type": "text", "text": "Running lookup."},
        {"type": "text", "text": "Keep [e~[ mid-text."},
    ]
    assert blocks[0] == {"type": "thinking", "thinking": "Plan.", "signature": "sig-1"}
    assert blocks[-1]["type"] == "tool_use" and blocks[-1]["id"] == "toolu_1"


@pytest.mark.parametrize("prefer_stream", [True, False])
def test_create_anthropic_message_strips_boundary_markers(prefer_stream):
    """Auxiliary create_anthropic_message strips markers on both SSE and non-streaming create() paths."""
    def responder(_path, body, _idx):
        if body.get("stream", False):
            frames = [
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_aux",
                        "type": "message",
                        "role": "assistant",
                        "model": "MiniMax-M3",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 5, "output_tokens": 0},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Auxiliary reply.\x1b[e"}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "~["}},
                {"type": "content_block_stop", "index": 0},
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": RAW_MARKER}},
                {"type": "content_block_stop", "index": 1},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 5}},
                {"type": "message_stop"},
            ]
            return ("text/event-stream", "".join(f"event: {f['type']}\ndata: {json.dumps(f)}\n\n" for f in frames).encode("utf-8"))
        return (
            "application/json",
            json.dumps(
                {
                    "id": "msg_aux",
                    "type": "message",
                    "role": "assistant",
                    "model": "MiniMax-M3",
                    "content": [
                        {"type": "text", "text": f"Auxiliary reply.{RAW_MARKER}"},
                        {"type": "text", "text": RAW_MARKER},
                    ],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 5, "output_tokens": 5},
                }
            ).encode("utf-8"),
        )

    seen_deltas: list[str] = []

    def on_event(event):
        if getattr(event, "type", None) == "content_block_delta":
            delta = getattr(event, "delta", None)
            if getattr(delta, "type", None) == "text_delta":
                seen_deltas.append(delta.text)

    with _mock_anthropic_server(responder) as (base_url, _):
        with httpx.Client(trust_env=False, timeout=15) as http_client:
            client = anthropic.Anthropic(
                api_key="dummy-key",
                base_url=base_url,
                max_retries=0,
                http_client=http_client,
            )
            msg = create_anthropic_message(
                client,
                {"model": "MiniMax-M3", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
                prefer_stream=prefer_stream,
                on_stream_event=on_event,
            )

    normalized = get_transport("anthropic_messages").normalize_response(msg)
    assert normalized.content == "Auxiliary reply."
    if prefer_stream:
        assert "".join(seen_deltas) == "Auxiliary reply."


def test_two_turn_agent_session_keeps_output_state_db_and_replay_clean(tmp_path, monkeypatch):
    """Two-turn AIAgent run over local Anthropic SSE never leaks markers into output, state.db, or replay."""
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    hermes_home = tmp_path / "hermes_home"
    (hermes_home / "logs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    def responder(_path, body, _call_index):
        last_user = _last_user_text(body)
        if "Summarise the release." in last_user:
            return ("text/event-stream", _sse_payload([f"The release has three parts.{RAW_MARKER}"], msg_id="msg_t1"))
        return ("text/event-stream", _sse_payload(["Owners: Alice and Bob.[e", "~["], msg_id="msg_t2"))

    with _mock_anthropic_server(responder) as (base_url, recorded):
        with (
            patch("tools.schemas.get_tool_definitions", return_value=[]),
            patch("tools.schemas.check_toolset_requirements", return_value={}),
            patch("run_agent._hermes_home", hermes_home),
            patch("agent.model_metadata.fetch_model_metadata", return_value={}),
        ):
            agent = AIAgent(
                api_key="test-minimax-key",
                base_url=f"{base_url}/anthropic",
                provider="minimax",
                api_mode="anthropic_messages",
                model="MiniMax-M3",
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
            )
        agent._cached_system_prompt = "You are concise."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False

        session_id = "sess-boundary-marker"
        db = storage_handle(hermes_home)
        seed_session(db, session_id, "cli", model="MiniMax-M3")
        agent._session_db = agent.persistence = db
        agent._session_db_created = True
        agent.session_id = session_id
        agent._last_flushed_db_idx = 0
        agent._flushed_db_message_ids = set()
        agent._flushed_db_message_session_id = None
        agent._persist_disabled = False

        streamed_turn1: list[str] = []
        agent.stream_delta_callback = lambda text: streamed_turn1.append(text) if text else None
        turn1 = agent.run_conversation("Summarise the release.")

        streamed_turn2: list[str] = []
        agent.stream_delta_callback = lambda text: streamed_turn2.append(text) if text else None
        turn2 = agent.run_conversation("And the owners?", conversation_history=turn1["messages"])

        persisted = conversation(db, session_id)

    assert "".join(streamed_turn1) == "The release has three parts."
    assert turn1["final_response"] == "The release has three parts."
    assert "".join(streamed_turn2) == "Owners: Alice and Bob."
    assert turn2["final_response"] == "Owners: Alice and Bob."

    assistant_rows = [m["content"] for m in persisted if m["role"] == "assistant"]
    assert assistant_rows == ["The release has three parts.", "Owners: Alice and Bob."]

    message_calls = [(p, b) for p, b in recorded if p.endswith("/v1/messages")]
    assert len(message_calls) == 2
    _turn2_path, turn2_body = message_calls[1]
    replayed_json = json.dumps(turn2_body["messages"])
    assert RAW_MARKER not in replayed_json
    assert "\\u001b[e~[" not in replayed_json
    assert DEGRADED_MARKER not in replayed_json
    assert "The release has three parts." in replayed_json
