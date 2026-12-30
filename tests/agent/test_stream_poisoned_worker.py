"""A poisoned managed llama-server worker is replaced once, never retried forever (#132778).

After a Metal OOM the child logs "backend is in error state ... recreate the backend to recover"
and answers every request HTTP 500 "Compute error" before a single token.

Contract: when this process's supervisor owns ``agent.base_url`` and the child serving the model
logged that state, a pre-delivery Compute error replaces that child and retries once, streaming or
not; a second verdict stops with a non-retryable error. Everything else (healthy-server 5xx, a
Compute error with no verdict for this model's child, an unmanaged route, a pending /stop) keeps
the ordinary retry policy. The supervisor and its log reader are real; the router is faked.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import FailoverReason, ManagedWorkerPoisonedError, classify_api_error
from hermes_cli.local_runtime import bootstrap
from hermes_cli.local_runtime.supervisor import LlamaServerSupervisor
from tests._fixtures.fake_llama_router import FakeRouter

MODEL = "qwen3-coder-30b"
OTHER = "gemma-4-12b"


class _ComputeError(Exception):
    """llama-server's 500 as the OpenAI SDK raises it."""

    def __init__(self):
        super().__init__("Error code: 500 - {'error': {'code': 500, 'message': 'Compute error.', 'type': 'server_error'}}")
        self.status_code = 500


@pytest.fixture
def managed(tmp_path, monkeypatch):
    router = FakeRouter(tmp_path / "llama-server.log")
    sup = LlamaServerSupervisor(tmp_path / "llama-server", tmp_path / "models", port=router.port,
                                log_path=router.log_path)
    monkeypatch.setattr(bootstrap, "_SUPERVISOR", sup)  # what get_supervisor() reads
    router.spawn(MODEL)
    router.spawn(OTHER)
    yield sup, router
    router.close()


def _make_agent(base_url, *, platform=None):
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="managed-key", base_url=base_url, model=MODEL, provider="custom", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=[], max_iterations=1,
        platform=platform,
    )
    agent.api_mode = "chat_completions"
    return agent


class _OkStream:
    """A two-chunk SSE stream. A plain iterator, not a MagicMock: the relay treats anything with
    a ``choices`` attribute as an already-completed response."""

    def __init__(self):
        def chunk(content, finish):
            delta = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, reasoning=None)
            return SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish)],
                                   model=MODEL, usage=None)

        self._chunks = iter([chunk("ok", None), chunk(None, "stop")])
        self.response = SimpleNamespace(headers={})

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._chunks)

    def close(self):
        pass


def _ok_response():
    message = SimpleNamespace(content="ok", tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)


PATHS = ["streaming", "non_streaming", "non_streaming_cron"]


def _send(managed, path, on_create):
    """One API call down ``path`` with ``on_create`` standing in for the wire."""
    sup, _ = managed
    agent = _make_agent(sup.base_url, platform="cron" if path == "non_streaming_cron" else None)
    client = MagicMock()
    client.chat.completions.create.side_effect = on_create
    client.chat.completions.with_raw_response.create.side_effect = AttributeError
    send = (agent._interruptible_streaming_api_call if path == "streaming" else agent._interruptible_api_call)
    with patch("run_agent.AIAgent._create_request_openai_client", return_value=client), \
            patch("run_agent.AIAgent._close_request_openai_client"), \
            patch("agent.chat_completion_helpers._chat_completion_capturing_headers",
                  lambda agent, client, kwargs: client.chat.completions.create(**kwargs)):
        return send({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})


def _wire(managed, path, fails):
    """A wire that raises a Compute error while ``fails(generation)``; records who served."""
    sup, _ = managed
    served_by = []

    def create(**kwargs):
        generation = sup.router_log.generation(MODEL)
        served_by.append(generation)
        if fails(generation):
            raise _ComputeError()
        return _OkStream() if path == "streaming" else _ok_response()

    return create, served_by


@pytest.mark.parametrize("path", PATHS)
def test_retry_after_compute_error_lands_on_the_replacement_worker(managed, path):
    _, router = managed
    router.poison(MODEL)
    create, served_by = _wire(managed, path, lambda generation: generation == 1)

    response = _send(managed, path, create)

    assert response.choices[0].message.content == "ok"
    assert served_by == [1, 2]
    assert router.unloads == [MODEL] and router.status[OTHER] == "loaded"


def test_replacement_retry_is_granted_on_top_of_an_empty_stream_budget(managed, monkeypatch):
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    managed[1].poison(MODEL)
    create, served_by = _wire(managed, "streaming", lambda generation: generation == 1)

    assert _send(managed, "streaming", create) is not None
    assert served_by == [1, 2]


@pytest.mark.parametrize("path", PATHS)
def test_poisoned_again_after_replacement_stops_after_exactly_one_retry(managed, path):
    sup, router = managed
    router.poison(MODEL)
    create, served_by = _wire(managed, path, lambda generation: True)

    def poisons_replacement(**kwargs):
        if sup.router_log.generation(MODEL) == 2:
            router.poison(MODEL)
        return create(**kwargs)

    with pytest.raises(ManagedWorkerPoisonedError) as info:
        _send(managed, path, poisons_replacement)

    assert served_by == [1, 2]
    assert router.unloads == [MODEL]
    verdict = classify_api_error(info.value, provider="custom", model=MODEL, base_url=sup.base_url)
    assert verdict.reason is FailoverReason.local_backend_poisoned and verdict.retryable is False


@pytest.mark.parametrize("path", PATHS)
def test_replacement_error_without_a_new_verdict_is_not_called_poisoned(managed, path):
    _, router = managed
    router.poison(MODEL)
    create, _ = _wire(managed, path, lambda generation: True)

    with pytest.raises(_ComputeError):
        _send(managed, path, create)
    assert router.unloads == [MODEL]


@pytest.mark.parametrize("path", PATHS)
def test_another_models_verdict_never_unloads_this_one(managed, path):
    _, router = managed
    router.poison(OTHER)
    create, _ = _wire(managed, path, lambda generation: True)

    with pytest.raises(_ComputeError):
        _send(managed, path, create)
    assert router.unloads == [] and router.loads == []


@pytest.mark.parametrize("path", PATHS)
def test_late_failure_from_a_child_already_replaced_is_retried_without_killing(managed, path):
    """Two sessions were on the old child; the first replaced it. The second's 500 arrives late."""
    sup, router = managed
    router.poison(MODEL)
    create, served_by = _wire(managed, path, lambda generation: generation == 1)

    def replaced_mid_request(**kwargs):
        try:
            return create(**kwargs)
        except _ComputeError:
            sup.recycle_model(MODEL, 1)  # the other session
            raise

    assert _send(managed, path, replaced_mid_request) is not None
    assert served_by == [1, 2]
    assert router.unloads == [MODEL]  # the other session's, and no more


@pytest.mark.parametrize("path", PATHS)
def test_a_replacement_that_cannot_start_is_terminal(managed, path):
    _, router = managed
    router.poison(MODEL)
    router.load_exits = True
    create, served_by = _wire(managed, path, lambda generation: True)

    with pytest.raises(ManagedWorkerPoisonedError, match="could not be started"):
        _send(managed, path, create)
    assert served_by == [1]


def test_stop_during_the_replacement_interrupts_instead_of_waiting(managed):
    sup, router = managed
    router.poison(MODEL)
    router.unload_sticks = True  # the replacement would take the full retirement deadline
    agent = _make_agent(sup.base_url)
    router.on_unload = lambda: setattr(agent, "_interrupt_requested", True)
    client = MagicMock()
    client.chat.completions.create.side_effect = _ComputeError()

    with patch("run_agent.AIAgent._create_request_openai_client", return_value=client), \
            patch("run_agent.AIAgent._close_request_openai_client"), \
            pytest.raises(InterruptedError):
        agent._interruptible_streaming_api_call({"model": MODEL, "messages": []})
    sup._stop_event.set()  # releases the recycle thread


def test_unmanaged_route_keeps_the_ordinary_policy(managed):
    from agent.chat_completion_local import PoisonedWorkerRecovery

    _, router = managed
    agent = SimpleNamespace(base_url="https://api.example.com/v1")
    assert PoisonedWorkerRecovery.start(agent, {"model": MODEL}) is None
