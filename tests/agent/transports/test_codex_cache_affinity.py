"""Codex subscription cache-affinity headers.

The ChatGPT Codex backend routes prompt-cache hits by the hyphenated
``session-id`` / ``thread-id`` headers and by the ``x-codex-turn-state``
sticky-routing token returned on the first response of a turn. The legacy
underscore ``session_id`` header is ignored by the backend, which collapsed
cache hits to a few percent.
"""

from types import SimpleNamespace

from agent.codex_runtime import run_codex_stream
from agent.transports.codex import ResponsesApiTransport

BACKEND_URL = "https://chatgpt.com/backend-api/codex"


def _build(transport, **overrides):
    params = {
        "model": "gpt-5.5",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "session_id": "physical-session",
        "cache_scope_id": "logical-session-root",
        "is_codex_backend": True,
        "base_url": BACKEND_URL,
    }
    params.update(overrides)
    return transport.build_kwargs(**params)


def test_codex_backend_sends_hyphenated_logical_session_and_thread_ids():
    transport = ResponsesApiTransport()
    headers = _build(transport)["extra_headers"]

    assert headers["session-id"] == "logical-session-root"
    assert headers["thread-id"] == "logical-session-root"
    assert "session_id" not in headers  # the backend ignores the underscore spelling
    # Official client: x-client-request-id tracks the thread id, originator identifies the client.
    assert headers["x-client-request-id"] == "logical-session-root"
    assert headers["originator"] == "hermes-agent"


def test_codex_affinity_ids_survive_compression_restart_and_resume():
    """The logical scope (not the physical transcript id) is what the backend caches by."""
    transport = ResponsesApiTransport()
    before = _build(transport, session_id="root", cache_scope_id="root")["extra_headers"]
    compressed = _build(transport, session_id="root-child-1", cache_scope_id="root")["extra_headers"]
    resumed = _build(transport, session_id="root-child-2", cache_scope_id="root")["extra_headers"]

    assert before["session-id"] == compressed["session-id"] == resumed["session-id"] == "root"
    assert before["thread-id"] == compressed["thread-id"] == resumed["thread-id"] == "root"
    assert before["x-client-request-id"] == compressed["x-client-request-id"] == "root"


def test_codex_originator_on_custom_codex_backend_matches_codex_cli_identity():
    transport = ResponsesApiTransport()
    headers = _build(
        transport,
        base_url="https://gateway.example.com/v1",
        cache_scope_id="stable-gateway-thread",
    )["extra_headers"]

    assert headers["originator"] == "codex_cli_rs"
    assert headers["thread-id"] == headers["session-id"] == headers["x-client-request-id"] == "stable-gateway-thread"


def test_codex_originator_override_is_preserved():
    transport = ResponsesApiTransport()
    headers = _build(
        transport,
        request_overrides={"extra_headers": {"originator": "custom-client"}},
    )["extra_headers"]

    assert headers["originator"] == "custom-client"
    assert headers["session-id"] == "logical-session-root"


def test_codex_turn_state_is_replayed_within_a_turn_and_reset_for_the_next():
    transport = ResponsesApiTransport()
    first = _build(transport, turn_id="turn-1")["extra_headers"]
    assert "x-codex-turn-state" not in first  # nothing captured and no request since turn start

    assert transport.record_codex_turn_state(
        turn_id="turn-1", scope="logical-session-root", token="turn-state-A",
    ) is True
    # First value of the turn is sticky (OnceLock semantics): later responses cannot replace it.
    assert transport.record_codex_turn_state(
        turn_id="turn-1", scope="logical-session-root", token="turn-state-B",
    ) is False
    replay = _build(transport, turn_id="turn-1")["extra_headers"]
    assert replay["x-codex-turn-state"] == "turn-state-A"

    # A new turn drops the old token; its own response installs the new one.
    next_turn = _build(transport, turn_id="turn-2")["extra_headers"]
    assert "x-codex-turn-state" not in next_turn
    assert transport.record_codex_turn_state(
        turn_id="turn-2", scope="logical-session-root", token="turn-state-C",
    ) is True
    assert _build(transport, turn_id="turn-2")["extra_headers"]["x-codex-turn-state"] == "turn-state-C"


def test_codex_turn_state_is_not_sent_across_different_logical_scopes():
    transport = ResponsesApiTransport()
    transport.record_codex_turn_state(turn_id="turn-1", scope="logical-session-root", token="turn-state-A")

    other_scope = _build(
        transport, turn_id="turn-1", session_id="other-session", cache_scope_id="other-root",
    )["extra_headers"]

    assert "x-codex-turn-state" not in other_scope


def test_run_codex_stream_captures_response_turn_state_header(monkeypatch):
    transport = ResponsesApiTransport()
    api_kwargs = _build(transport, turn_id="turn-stream")
    assert "x-codex-turn-state" not in api_kwargs["extra_headers"]

    class _RawStream:
        def __init__(self):
            self.response = SimpleNamespace(headers={"x-codex-turn-state": "sticky-123"})

        def __iter__(self):
            yield {"type": "response.created", "response": {"id": "fixture", "status": "in_progress"}}
            yield {"type": "response.output_text.delta", "delta": "Yes."}
            yield {"type": "response.completed", "response": {"id": "fixture", "status": "completed"}}

    def create(**_):
        return _RawStream()

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    agent = SimpleNamespace(
        session_id="physical-session",
        provider="openai-codex",
        model="gpt-5.5",
        _interrupt_requested=False,
        _current_turn_id="turn-stream",
        _last_api_first_chunk_at=None,
        _touch_activity=lambda *_: None,
        _fire_stream_delta=lambda *_: None,
        _fire_reasoning_delta=lambda *_: None,
        _client_log_context=lambda: "",
        _get_transport=lambda: transport,
    )

    result = run_codex_stream(agent, api_kwargs, client=client)

    assert result.output_text == "Yes."
    follow_up = _build(transport, turn_id="turn-stream")["extra_headers"]
    assert follow_up["x-codex-turn-state"] == "sticky-123"
    next_turn = _build(transport, turn_id="turn-stream-next")["extra_headers"]
    assert "x-codex-turn-state" not in next_turn
