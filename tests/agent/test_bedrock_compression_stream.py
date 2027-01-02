"""Bedrock compression summaries keep their own read budget and stream progress (#101088).

The summary route used blocking ``Converse`` on botocore's default 60 s read timeout while Hermes reported
a 300 s compression budget, so long summaries died at 60.05 s with no progress signal. These tests drive the
real ``call_llm`` / ``async_call_llm`` / ``call_converse`` over real boto3 clients. A botocore
``before-call`` handler answers each operation in-process (the SDK's own short-circuit hook), so no request
leaves the machine and no Hermes code is replaced. Config is a real ``config.yaml`` in the sandboxed home.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import unquote

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

boto3 = pytest.importorskip("boto3")
from botocore.awsrequest import AWSResponse
from botocore.eventstream import ChecksumMismatch
from botocore.exceptions import ClientError, EventStreamError
from urllib3.exceptions import IncompleteRead, ProtocolError, ReadTimeoutError
from urllib3.exceptions import SSLError as Urllib3SSLError

from agent import auxiliary_client as aux
from agent import bedrock_adapter
from agent.errors import EmptyStreamError
from hermes_cli.config_store import ConfigStore
from tests.fakes.fake_llm_provider import FakeLLMServer

REGION = "us-east-1"
RUNTIME_URL = f"https://bedrock-runtime.{REGION}.amazonaws.com"
NOVA = "us.amazon.nova-pro-v1:0"
LLAMA = "us.meta.llama4-maverick-17b-instruct-v1:0"  # the configured fallback model
BOTOCORE_DEFAULT_READ_TIMEOUT = 60
MESSAGES = [{"role": "user", "content": "summarize"}]
STREAM_DENIED = {"Error": {"Code": "AccessDeniedException",
                           "Message": "User is not authorized to perform: bedrock:InvokeModelWithResponseStream"}}
COMPLETE = {"output": {"message": {"role": "assistant", "content": [{"text": "complete"}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4}}
PROPERTY = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def _complete(operation: str, model_id: str = NOVA) -> tuple[int, dict]:
    return 200, COMPLETE


class Wire:
    """``before-call`` handler: records (operation, serving client's read timeout, request body, model id)
    and answers from ``responder(operation, model_id) -> (status, parsed)``; status >= 300 makes botocore raise."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float, dict, str]] = []
        self.clients: list[object] = []  # the serving client's config per call, kept alive (a new one = a new client)
        self.responder = _complete
        self.on_call = None  # runs after each recorded call, before the answer (a host giving up mid-dispatch)

    def __call__(self, model, params, context, **_kwargs):
        model_id = unquote(params["url"].split("/model/", 1)[1].split("/", 1)[0])
        self.calls.append((model.name, context["client_config"].read_timeout, json.loads(params["body"] or b"{}"),
                           model_id))
        self.clients.append(context["client_config"])
        if self.on_call is not None:
            self.on_call()
        status, parsed = self.responder(model.name, model_id)
        return AWSResponse(params["url"], status, {}, None), parsed

    def reset(self, responder=None) -> None:
        self.calls.clear()
        self.clients.clear()
        self.responder = responder or _complete
        self.on_call = None
        bedrock_adapter.reset_client_cache()

    def ops(self) -> list[tuple]:
        return [(op, timeout) for op, timeout, _body, _model in self.calls]


class Stream:
    """A ConverseStream ``stream``: iterable of events that records how far it was read and whether it
    was closed (botocore's ``EventStream`` exposes the same ``close()``)."""

    def __init__(self, events: list, on_pull=None) -> None:
        self._events = events
        self._on_pull = on_pull
        self.pulled = 0
        self.closed = False

    def __iter__(self):
        for event in self._events:
            if self._on_pull is not None:
                self._on_pull(self.pulled)
            self.pulled += 1
            if isinstance(event, BaseException):  # botocore raises a fault frame from the iterator itself
                raise event
            yield event

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def wire(monkeypatch):
    for name, value in {"AWS_ACCESS_KEY_ID": "AKIA-TEST", "AWS_SECRET_ACCESS_KEY": "test-secret",
                        "AWS_EC2_METADATA_DISABLED": "true", "AWS_REGION": REGION,
                        "AWS_DEFAULT_REGION": REGION}.items():
        monkeypatch.setenv(name, value)
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    bedrock_adapter.reset_client_cache()
    boto3.setup_default_session()
    handler = Wire()
    unique_id = f"hermes-test-{uuid.uuid4().hex}"
    boto3.DEFAULT_SESSION.events.register("before-call.bedrock-runtime", handler, unique_id=unique_id)
    yield handler
    boto3.DEFAULT_SESSION.events.unregister("before-call.bedrock-runtime", unique_id=unique_id)
    bedrock_adapter.reset_client_cache()


def write_config(extra: str = "", *, compression: str = "", providers: str = "") -> None:
    """Install a real config.yaml routing compression and titles to Bedrock (plus *extra* YAML)."""
    route = f"    provider: bedrock\n    model: {NOVA}\n"
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        f"bedrock:\n  region: {REGION}\n{providers}auxiliary:\n{extra}  compression:\n{route}{compression}"
        f"  title_generation:\n{route}", encoding="utf-8")
    ConfigStore.clear_all_caches()


@pytest.fixture
def bedrock_aux(wire):
    write_config()
    yield wire
    ConfigStore.clear_all_caches()


# --- stream frames -----------------------------------------------------------------------------

_delta_text = st.one_of(st.just(""), st.text(alphabet="abcxyz ", min_size=1, max_size=6))


@st.composite
def summary_frames(draw, *, complete=None) -> tuple[list[dict], list[bool], str, bool]:
    """A ConverseStream for one summary: optional reasoning block, a text block whose deltas may be
    empty, then messageStop (unless incomplete) and usage. Returns (events, has_content flags, text)."""
    reasoning = draw(st.lists(_delta_text, max_size=3))
    texts = draw(st.lists(_delta_text, min_size=1, max_size=6))
    complete = draw(st.booleans()) if complete is None else complete
    events: list[dict] = [{"messageStart": {"role": "assistant"}}]
    events += [{"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": r}}}}
               for r in reasoning]
    if reasoning:
        events.append({"contentBlockStop": {"contentBlockIndex": 0}})
    events += [{"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": t}}} for t in texts]
    events.append({"contentBlockStop": {"contentBlockIndex": 1}})
    if complete:
        events.append({"messageStop": {"stopReason": "end_turn"}})
    events.append({"metadata": {"usage": {"inputTokens": 100, "outputTokens": 5}}})
    content = [bool(event.get("contentBlockDelta", {}).get("delta", {}).get("text")
                    or event.get("contentBlockDelta", {}).get("delta", {}).get("reasoningContent", {}).get("text"))
               for event in events]
    return events, content, "".join(texts), complete


class Ticks:
    """Real aux hooks: forward progress and provider-response timing, with the ticking thread."""

    def __init__(self) -> None:
        self.progress: list[int] = []
        self.timing: list[int] = []

    def scope(self) -> contextlib.ExitStack:
        stack = contextlib.ExitStack()
        stack.enter_context(aux.aux_progress_hook(lambda: self.progress.append(threading.get_ident())))
        stack.enter_context(aux._aux_thread_local_hook(
            aux._aux_provider_response, lambda: self.timing.append(threading.get_ident())))
        return stack


# --- properties --------------------------------------------------------------------------------

@PROPERTY
@given(frames=summary_frames())
def test_stream_progress_ticks_only_for_content_and_before_completion(wire, frames):
    """Each frame is reported as it is read: forward progress for a nonempty delta only (framing and
    empty deltas count toward timing), the summary text is the joined deltas, a stream without
    messageStop never becomes a summary (it is an interrupted transfer), and the stream is closed on every exit."""
    events, content, text, complete = frames
    ticks = Ticks()
    seen_at_pull: list[int] = []
    stream = Stream(events, on_pull=lambda _i: seen_at_pull.append(len(ticks.progress)))
    wire.reset(lambda *_: (200, {"stream": stream}))
    with ticks.scope():
        if complete:
            reply = bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300,
                                                  on_progress=aux._bedrock_aux_progress)
            assert (reply.choices[0].message.content or "") == text
        else:
            with pytest.raises(ConnectionError) as interrupted:  # an interrupted transfer the ladder recovers
                bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300,
                                              on_progress=aux._bedrock_aux_progress)
            assert isinstance(interrupted.value.__cause__, EmptyStreamError)
    assert wire.ops() == [("ConverseStream", 300)]
    assert seen_at_pull == [sum(content[:i]) for i in range(len(events))]  # progress precedes completion
    assert len(ticks.progress) == sum(content)
    assert len(ticks.timing) == len(events)
    assert stream.closed and stream.pulled == len(events)


@PROPERTY
@given(frames=summary_frames(complete=True), data=st.data(), mode=st.sampled_from(["deadline", "cancel"]))
def test_host_deadline_or_cancel_stops_the_stream_at_that_frame(wire, frames, data, mode):
    """The host's deadline (read live per frame) or an explicit cancel stops the summary at the frame
    where it fires: no partial summary, nothing read past that frame, stream closed."""
    events, content, _text, _complete = frames
    stop_at = data.draw(st.integers(min_value=0, max_value=len(events) - 1))
    stream = Stream(events)
    wire.reset(lambda *_: (200, {"stream": stream}))
    ticks = Ticks()
    expired = lambda: stream.pulled > stop_at  # frame ``stop_at`` has been read
    deadline = (lambda: 0.0 if expired() else None) if mode == "deadline" else None
    expected = TimeoutError if mode == "deadline" else aux.AuxiliaryExplicitCancellation
    with (ticks.scope(), aux.aux_stream_deadline(deadline),
          aux.aux_interrupt_protection(cancel_check=expired if mode == "cancel" else None),
          pytest.raises(expected)):
        bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300,
                                      on_progress=aux._bedrock_aux_progress)
    assert stream.pulled == stop_at + 1
    assert stream.closed
    assert len(ticks.progress) == sum(content[:stop_at])


@PROPERTY
@given(budget=st.one_of(st.none(), st.integers(min_value=1, max_value=7200)), frames=summary_frames(complete=True))
def test_compression_streams_on_its_own_read_budget(bedrock_aux, budget, frames):
    """Through the real call_llm: the summary is a ConverseStream on a client whose read timeout is the
    effective compression budget (an explicit timeout, else the 300 s floor); the budget never enters
    the request body, and the chat client keeps botocore's default."""
    events, content, text, _complete = frames
    stream = Stream(events)
    bedrock_aux.reset(lambda *_: (200, {"stream": stream}))
    ticks = Ticks()
    with ticks.scope():
        response = aux.call_llm("compression", messages=MESSAGES, timeout=budget)
    expected = budget or aux._COMPRESSION_TIMEOUT_FLOOR_SECONDS
    assert bedrock_aux.ops() == [("ConverseStream", expected)]
    assert "timeout" not in json.dumps(bedrock_aux.calls[0][2])
    assert (response.choices[0].message.content or "") == text
    assert len(ticks.progress) >= sum(content) and stream.closed
    chat = bedrock_adapter._get_bedrock_runtime_client(REGION, NOVA)
    assert chat.meta.config.read_timeout == BOTOCORE_DEFAULT_READ_TIMEOUT


@PROPERTY
@given(budget=st.integers(min_value=1, max_value=7200))
def test_stream_permission_denial_falls_back_to_converse_on_the_same_budget(bedrock_aux, budget):
    """An IAM denial of InvokeModelWithResponseStream at dispatch still produces the summary through
    Converse, on the same compression read budget (not the 60 s chat default)."""
    bedrock_aux.reset(lambda op, _model: (400, STREAM_DENIED) if op == "ConverseStream" else (200, COMPLETE))
    response = aux.call_llm("compression", messages=MESSAGES, timeout=budget)
    assert response.choices[0].message.content == "complete"
    assert bedrock_aux.ops() == [("ConverseStream", budget),
                                                                           ("Converse", budget)]


# --- regressions -------------------------------------------------------------------------------

def test_async_compression_ticks_progress_from_the_worker_thread(bedrock_aux):
    """async_call_llm runs the Bedrock adapter on an asyncio.to_thread worker: the caller's progress
    hooks reach that worker, so the host sees progress while the summary streams."""
    events = [{"messageStart": {"role": "assistant"}},
              {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hand"}}},
              {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "off"}}},
              {"contentBlockStop": {"contentBlockIndex": 0}}, {"messageStop": {"stopReason": "end_turn"}}]
    seen_at_pull: list[int] = []
    ticks = Ticks()
    stream = Stream(events, on_pull=lambda _i: seen_at_pull.append(len(ticks.progress)))
    bedrock_aux.reset(lambda *_: (200, {"stream": stream}))
    with ticks.scope():
        response = asyncio.run(aux.async_call_llm("compression", messages=MESSAGES, timeout=450))
    assert response.choices[0].message.content == "handoff"
    assert bedrock_aux.ops() == [("ConverseStream", 450)]
    assert seen_at_pull[:4] == [0, 0, 1, 2]
    assert ticks.progress and threading.get_ident() not in set(ticks.progress)


def test_non_summary_task_keeps_converse_on_the_model_budget(bedrock_aux):
    """Only the summary route changes: another auxiliary task with no progress hook keeps one Converse
    on the model/provider budget (botocore's default here), whatever timeout it was given."""
    bedrock_aux.reset()
    response = aux.call_llm("title_generation", messages=MESSAGES, timeout=450)
    assert response.choices[0].message.content == "complete"
    assert bedrock_aux.ops() == [("Converse", BOTOCORE_DEFAULT_READ_TIMEOUT)]


def test_other_stream_errors_never_fall_back_to_converse(wire):
    """Only the streaming-permission denial downgrades; any other dispatch error surfaces unchanged."""
    wire.reset(lambda *_: (400, {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}))
    with pytest.raises(ClientError, match="ThrottlingException"):
        bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300, on_progress=aux._bedrock_aux_progress)
    assert [op for op, *_ in wire.calls] == ["ConverseStream"]


# --- review follow-ups: fault frames, non-streaming models, longer configured budgets, host deadline ---------

SUMMARY = [{"messageStart": {"role": "assistant"}},
           {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "summary"}}},
           {"contentBlockStop": {"contentBlockIndex": 0}}, {"messageStop": {"stopReason": "end_turn"}}]
FAULT_CODES = ("serviceUnavailableException", "internalServerException", "modelStreamErrorException")


def fault_frame(code: str) -> EventStreamError:
    """The exception botocore's EventStream raises for a ConverseStream fault frame (no HTTP status)."""
    return EventStreamError({"Error": {"Code": code, "Message": "upstream blip"}}, "ConverseStream")


def validation(message: str) -> tuple[int, dict]:
    return 400, {"Error": {"Code": "ValidationException", "Message": message}}


_cannot_stream = st.sampled_from([
    "The model is unsupported for streaming.",
    "This model doesn't support the ConverseStream operation in streaming mode.",
    "This model does not support streaming.",
    "Streaming is not supported for this inference profile.",
])
# Rejections that must surface: the operation name in ``str(exc)`` says "ConverseStream" for all of them.
_other_rejection = st.sampled_from([
    "malformed input request: #/messages/0: extraneous key [foo] is not permitted",
    "The model doesn't support the temperature field.",
    "The provided model identifier is invalid.",
])


@PROPERTY
@given(message=_cannot_stream, budget=st.integers(min_value=1, max_value=7200))
def test_model_that_cannot_stream_falls_back_to_converse_on_the_same_budget(bedrock_aux, message, budget):
    """A model or profile Bedrock refuses to stream (a ValidationException at dispatch) still produces the
    summary through Converse, on the same compression read budget."""
    bedrock_aux.reset(lambda op, _model: validation(message) if op == "ConverseStream" else (200, COMPLETE))
    response = aux.call_llm("compression", messages=MESSAGES, timeout=budget)
    assert response.choices[0].message.content == "complete"
    assert bedrock_aux.ops() == [("ConverseStream", budget), ("Converse", budget)]


@PROPERTY
@given(message=_other_rejection)
def test_unrelated_validation_errors_never_fall_back_to_converse(wire, message):
    """Only a refusal to stream downgrades: any other ValidationException surfaces after one request."""
    wire.reset(lambda *_: validation(message))
    with pytest.raises(ClientError, match="ValidationException"):
        bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300, on_progress=aux._bedrock_aux_progress)
    assert [op for op, *_ in wire.calls] == ["ConverseStream"]


@PROPERTY
@given(denial=st.one_of(_cannot_stream.map(validation), st.just((400, STREAM_DENIED))),
       mode=st.sampled_from(["deadline", "cancel"]))
def test_no_converse_fallback_after_the_host_gave_up(wire, denial, mode):
    """A host that cancelled or passed its deadline while the stream request was pending starts no
    Converse fallback: the stop surfaces with the single ConverseStream request."""
    gave_up = threading.Event()
    wire.reset(lambda *_: denial)
    wire.on_call = gave_up.set
    deadline = (lambda: 0.0 if gave_up.is_set() else None) if mode == "deadline" else None
    expected = TimeoutError if mode == "deadline" else aux.AuxiliaryExplicitCancellation
    with (aux.aux_stream_deadline(deadline), pytest.raises(expected),
          aux.aux_interrupt_protection(cancel_check=gave_up.is_set if mode == "cancel" else None)):
        bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300, on_progress=aux._bedrock_aux_progress)
    assert [op for op, *_ in wire.calls] == ["ConverseStream"]


_seconds = st.one_of(st.none(), st.integers(min_value=30, max_value=1800))


@PROPERTY
@given(provider_timeout=_seconds, model_timeout=_seconds, task_timeout=_seconds,
       caller=st.one_of(_seconds, st.just(300)))  # an explicit 300 equals the floor's value yet stays exact
def test_summary_read_budget_honors_explicit_and_longer_configured_timeouts(
        bedrock_aux, provider_timeout, model_timeout, task_timeout, caller):
    """An explicit caller or task budget is the read timeout exactly. When only the 300 s floor chose the
    budget (no task value, or one below the floor), a longer providers.bedrock model (else provider)
    timeout keeps winning."""
    providers = "providers:\n  bedrock:\n"
    providers += f"    request_timeout_seconds: {provider_timeout}\n" if provider_timeout else ""
    providers += f"    models:\n      {NOVA}:\n        timeout_seconds: {model_timeout}\n" if model_timeout else ""
    write_config(compression=f"    timeout: {task_timeout}\n" if task_timeout else "", providers=providers)
    bedrock_aux.reset(lambda *_: (200, {"stream": Stream(SUMMARY)}))
    aux.call_llm("compression", messages=MESSAGES, timeout=caller)
    floor = aux._COMPRESSION_TIMEOUT_FLOOR_SECONDS
    configured = model_timeout or provider_timeout or 0
    if caller is not None:
        expected = caller
    elif task_timeout is not None and task_timeout >= floor:
        expected = task_timeout
    else:
        expected = max(floor, configured)
    assert bedrock_aux.ops() == [("ConverseStream", expected)]


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("entry,expected", [("", 810), ("        timeout: 300\n", 300)])
def test_equal_fallback_budget_preserves_its_origin(bedrock_aux, mode, entry, expected):
    """300 chosen by the floor yields to a longer model budget. An explicit 300 does not."""
    write_config("  transient_retries: 1\n",
                 compression=f"    fallback_chain:\n      - provider: bedrock\n        model: {LLAMA}\n{entry}",
                 providers=f"providers:\n  bedrock:\n    models:\n      {LLAMA}:\n        timeout_seconds: 810\n")
    bedrock_aux.reset(lambda op, model_id: (200, COMPLETE) if op == "Converse" else (200, {"stream": Stream(
        SUMMARY if model_id == LLAMA else SUMMARY[:2] + [fault_frame(FAULT_CODES[0])])}))
    if mode == "sync":
        aux.call_llm("compression", messages=MESSAGES)
    else:
        asyncio.run(aux.async_call_llm("compression", messages=MESSAGES))
    assert [(timeout, model) for op, timeout, _, model in bedrock_aux.calls if op == "ConverseStream"] == [
        (300, NOVA), (300, NOVA), (expected, LLAMA)]


def _fallback_config(retries: int) -> None:
    write_config(f"  transient_retries: {retries}\n",
                 compression=f"    fallback_chain:\n      - provider: bedrock\n        model: {LLAMA}\n",
                 providers=f"providers:\n  bedrock:\n    models:\n      {LLAMA}:\n        timeout_seconds: 810\n")


@pytest.mark.parametrize("code", FAULT_CODES)
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_mid_stream_fault_is_retried_then_falls_back(bedrock_aux, code, mode):
    """A fault frame after the stream opened is a transient provider error, as the same 5xx from Converse
    was: retried on Bedrock, then served by the configured fallback, which keeps its own model timeout
    (810 s) instead of inheriting the 300 s floor."""
    _fallback_config(1)
    bedrock_aux.reset(lambda op, model_id: (200, COMPLETE) if op == "Converse" else (200, {"stream": Stream(
        SUMMARY if model_id == LLAMA else SUMMARY[:2] + [fault_frame(code)])}))
    call = aux.call_llm("compression", messages=MESSAGES) if mode == "sync" else asyncio.run(
        aux.async_call_llm("compression", messages=MESSAGES))
    assert call.choices[0].message.content == "summary"
    # Only the summary streams count: choosing the fallback may first probe its context window with Converse.
    assert [(timeout, model_id) for op, timeout, _body, model_id in bedrock_aux.calls if op == "ConverseStream"] == [
        (300, NOVA), (300, NOVA), (810, LLAMA)]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_expired_host_deadline_sends_no_retry_or_fallback(bedrock_aux, mode):
    """Once the host's deadline has passed, neither a same-provider retry nor the configured fallback may
    start another request: the summary's own error surfaces after the single Bedrock stream. Covers a
    deadline hit mid-stream and a fault frame arriving after the host already gave up."""
    _fallback_config(1)
    for tail, expected in ((SUMMARY[1:], TimeoutError), ([fault_frame("serviceUnavailableException")], EventStreamError)):
        gave_up = threading.Event()
        stream = Stream([SUMMARY[0], *tail], on_pull=lambda i: gave_up.set() if i >= 1 else None)
        bedrock_aux.reset(lambda *_: (200, {"stream": stream}))
        with aux.aux_stream_deadline(lambda: 0.0 if gave_up.is_set() else None), pytest.raises(expected):
            if mode == "sync":
                aux.call_llm("compression", messages=MESSAGES)
            else:
                asyncio.run(aux.async_call_llm("compression", messages=MESSAGES))
        assert [(op, model_id) for op, _t, _b, model_id in bedrock_aux.calls] == [("ConverseStream", NOVA)]


def test_deadline_passing_during_retry_backoff_sends_no_retry(bedrock_aux):
    """A fault frame before the host's deadline earns a same-provider retry, but a deadline that passes
    during its backoff (1 s) stops the walk: no second Bedrock request and no fallback. The deadline is
    anchored at the first request (0.3 s after it), so client setup time cannot spend it early."""
    _fallback_config(1)
    bedrock_aux.reset(lambda op, _model: (200, COMPLETE) if op == "Converse" else (200, {"stream": Stream(
        [SUMMARY[0], fault_frame("serviceUnavailableException")])}))
    sent_at: list[float] = []
    bedrock_aux.on_call = lambda: sent_at.append(time.monotonic())
    with aux.aux_stream_deadline(lambda: sent_at[0] + 0.3 if sent_at else None), pytest.raises(EventStreamError):
        aux.call_llm("compression", messages=MESSAGES)
    assert time.monotonic() >= sent_at[0] + 0.3
    assert [(op, model_id) for op, _t, _b, model_id in bedrock_aux.calls] == [("ConverseStream", NOVA)]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_deadline_reached_inside_a_fallback_starts_no_further_entry(bedrock_aux, mode):
    """The primary faults before the deadline, so the walk starts; the first fallback (another Bedrock model)
    reaches the host's deadline while streaming. The next entry, a healthy loopback OpenAI-compatible
    endpoint, is never contacted: no model probe, no summary request."""
    with FakeLLMServer([], record_get=True) as later:
        write_config("  transient_retries: 0\n", compression=(
            f"    fallback_chain:\n      - provider: bedrock\n        model: {LLAMA}\n"
            f"      - provider: custom\n        model: fake-model\n        base_url: {later.base_url}\n"
            f"        api_key: sk-loopback\n"))
        gave_up = threading.Event()

        def responder(op: str, model_id: str) -> tuple[int, dict]:
            if op == "Converse":
                return 200, COMPLETE
            if model_id == LLAMA:
                return 200, {"stream": Stream(SUMMARY, on_pull=lambda i: gave_up.set() if i >= 1 else None)}
            return 200, {"stream": Stream([SUMMARY[0], fault_frame("serviceUnavailableException")])}
        bedrock_aux.reset(responder)
        with aux.aux_stream_deadline(lambda: 0.0 if gave_up.is_set() else None), pytest.raises(
                (TimeoutError, EventStreamError)):
            if mode == "sync":
                aux.call_llm("compression", messages=MESSAGES)
            else:
                asyncio.run(aux.async_call_llm("compression", messages=MESSAGES))
        streamed = [model_id for op, _t, _b, model_id in bedrock_aux.calls if op == "ConverseStream"]
        assert streamed[-1] == LLAMA and streamed.count(LLAMA) == 1
        assert later.requests == []


@PROPERTY
@given(kinds=st.lists(st.sampled_from(["call", "retry_same_provider", "fallback", "wait"]), min_size=1, max_size=6),
       expire_after=st.integers(min_value=0, max_value=6), mode=st.sampled_from(["sync", "async"]))
def test_ladder_driver_sends_no_step_after_the_host_deadline(kinds, expire_after, mode):
    """Every recovery step (retry, rung, fallback entry, credential refresh) runs through the ladder driver:
    once the host's deadline passes, no further request step is performed; ``wait`` steps don't count as
    requests. The last failure surfaces (a timeout when nothing failed yet), and the ladder is closed."""
    performed: list[str] = []
    errors = [RuntimeError(f"step {i} failed") for i in range(len(kinds))]
    closed = threading.Event()

    def ladder():
        try:
            for index, kind in enumerate(kinds):
                with contextlib.suppress(RuntimeError):
                    yield aux._LadderStep(kind, (0.0,) if kind == "wait" else (index,))
            return "exhausted"
        finally:
            closed.set()

    def perform(step) -> None:
        performed.append(step.kind)
        raise errors[step.args[0]]

    async def perform_async(step) -> None:
        perform(step)

    requests_before_expiry = [k for k in kinds if k != "wait"][:expire_after]
    deadline = lambda: 0.0 if len(performed) >= len(requests_before_expiry) else None
    outcome: object
    with aux.aux_stream_deadline(deadline):
        try:
            outcome = (aux._drive_ladder(ladder(), perform) if mode == "sync"
                       else asyncio.run(aux._drive_ladder_async(ladder(), perform_async)))
        except (RuntimeError, TimeoutError) as exc:
            outcome = exc
    total_requests = sum(k != "wait" for k in kinds)
    assert performed == requests_before_expiry
    if len(requests_before_expiry) == total_requests:
        assert outcome == "exhausted"
    else:
        expected = errors[[i for i, k in enumerate(kinds) if k != "wait"][len(performed) - 1]] if performed else None
        assert outcome is expected if expected else isinstance(outcome, TimeoutError)
        assert closed.is_set()


INTERRUPTIONS = {
    # kind: (what the stream raises mid-summary, stale connection to evict, read timeout = no same-provider retry)
    "dropped": (lambda: ProtocolError("Connection broken: IncompleteRead(10 bytes read)", IncompleteRead(10, 5)),
                True, False),
    "read_timeout": (lambda: ReadTimeoutError(None, RUNTIME_URL, "Read timed out."), True, True),
    "tls": (lambda: Urllib3SSLError("EOF occurred in violation of protocol"), True, False),
    "corrupt_frame": (lambda: ChecksumMismatch(1, 2), False, False),
    "no_message_stop": (None, False, False),
}


@pytest.mark.parametrize("kind", sorted(INTERRUPTIONS))
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_interrupted_summary_stream_recovers_like_an_interrupted_converse(bedrock_aux, kind, mode):
    """A summary stream cut mid-transfer (dropped connection, read timeout, TLS failure, corrupt frame, or
    no messageStop) gets the recovery an interrupted blocking Converse got: a same-provider retry (except
    after a full read timeout on the critical path), then the configured fallback, and a stale connection
    evicts the cached client. The partial summary is never returned."""
    make_error, stale, timed_out = INTERRUPTIONS[kind]
    _fallback_config(1)
    tail = [make_error()] if make_error else [SUMMARY[2]]  # the stream just ends, before messageStop
    bedrock_aux.reset(lambda op, model_id: (200, COMPLETE) if op == "Converse" else (200, {"stream": Stream(
        SUMMARY if model_id == LLAMA else SUMMARY[:2] + tail)}))
    call = aux.call_llm("compression", messages=MESSAGES) if mode == "sync" else asyncio.run(
        aux.async_call_llm("compression", messages=MESSAGES))
    assert call.choices[0].message.content == "summary"  # the fallback's whole summary, not the partial one
    streams = [(model_id, client) for (op, _t, _b, model_id), client in zip(bedrock_aux.calls, bedrock_aux.clients)
               if op == "ConverseStream"]
    assert [model_id for model_id, _client in streams] == [NOVA] * (1 if timed_out else 2) + [LLAMA]
    first_client = streams[0][1]
    bedrock_aux.clients.clear()  # keep the client cache: only the recovery above may have dropped the client
    bedrock_aux.responder = lambda *_: (200, {"stream": Stream(SUMMARY)})
    aux.call_llm("compression", messages=MESSAGES)
    rebuilt = bedrock_aux.clients[-1] is not first_client
    assert rebuilt == stale  # only a stale connection drops the cached client


@pytest.mark.parametrize("caller", [None, 450])
def test_credentialless_primary_fallback_entry_timeout_yields_to_a_caller_timeout(bedrock_aux, monkeypatch, caller):
    """A fallback entry standing in for a credential-less primary keeps its own timeout (810 s) only when the
    caller passed none: an explicit per-call timeout (450 s) wins."""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    path.write_text(
        f"bedrock:\n  region: {REGION}\nauxiliary:\n  compression:\n    provider: deepseek\n    model: deepseek-chat\n"
        f"    fallback_chain:\n      - provider: bedrock\n        model: {LLAMA}\n        timeout: 810\n",
        encoding="utf-8")
    ConfigStore.clear_all_caches()
    bedrock_aux.reset(lambda op, _model: (200, COMPLETE) if op == "Converse" else (200, {"stream": Stream(SUMMARY)}))
    assert aux.call_llm("compression", messages=MESSAGES, timeout=caller).choices[0].message.content == "summary"
    assert [timeout for op, timeout, *_ in bedrock_aux.calls if op == "ConverseStream"] == [caller or 810]


def test_credentialless_primary_uses_the_fallback_entry_timeout(bedrock_aux, monkeypatch):
    """When the primary has no credentials and a configured Bedrock fallback serves the first request,
    that entry's own timeout is its read budget, not the task's."""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    path.write_text(
        f"bedrock:\n  region: {REGION}\nauxiliary:\n  compression:\n    provider: deepseek\n    model: deepseek-chat\n"
        f"    timeout: 450\n    fallback_chain:\n      - provider: bedrock\n        model: {LLAMA}\n        timeout: 810\n",
        encoding="utf-8")
    ConfigStore.clear_all_caches()
    bedrock_aux.reset(lambda op, _model: (200, COMPLETE) if op == "Converse" else (200, {"stream": Stream(SUMMARY)}))
    assert aux.call_llm("compression", messages=MESSAGES).choices[0].message.content == "summary"
    assert [(timeout, model_id) for op, timeout, _b, model_id in bedrock_aux.calls if op == "ConverseStream"] == [
        (810, LLAMA)]  # any Converse is the fallback's context-window probe
