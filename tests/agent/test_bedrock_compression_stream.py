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
import uuid
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

boto3 = pytest.importorskip("boto3")
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ClientError

from agent import auxiliary_client as aux
from agent import bedrock_adapter
from agent.errors import EmptyStreamError

REGION = "us-east-1"
NOVA = "us.amazon.nova-pro-v1:0"
BOTOCORE_DEFAULT_READ_TIMEOUT = 60
MESSAGES = [{"role": "user", "content": "summarize"}]
STREAM_DENIED = {"Error": {"Code": "AccessDeniedException",
                           "Message": "User is not authorized to perform: bedrock:InvokeModelWithResponseStream"}}
COMPLETE = {"output": {"message": {"role": "assistant", "content": [{"text": "complete"}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4}}
PROPERTY = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


class Wire:
    """``before-call`` handler: records (operation, serving client's read timeout, request body) and
    answers from ``responder(operation) -> (status, parsed)``; a status >= 300 makes botocore raise."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float, dict]] = []
        self.responder = lambda operation: (200, COMPLETE)

    def __call__(self, model, params, context, **_kwargs):
        self.calls.append((model.name, context["client_config"].read_timeout, json.loads(params["body"] or b"{}")))
        status, parsed = self.responder(model.name)
        return AWSResponse(params["url"], status, {}, None), parsed

    def reset(self, responder=None) -> None:
        self.calls.clear()
        self.responder = responder or (lambda operation: (200, COMPLETE))
        bedrock_adapter.reset_client_cache()


class Stream:
    """A ConverseStream ``stream``: iterable of events that records how far it was read and whether it
    was closed (botocore's ``EventStream`` exposes the same ``close()``)."""

    def __init__(self, events: list[dict], on_pull=None) -> None:
        self._events = events
        self._on_pull = on_pull
        self.pulled = 0
        self.closed = False

    def __iter__(self):
        for event in self._events:
            if self._on_pull is not None:
                self._on_pull(self.pulled)
            self.pulled += 1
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


@pytest.fixture
def bedrock_aux(wire):
    """Route the compression and title tasks to Bedrock through a real config.yaml."""
    route = f"    provider: bedrock\n    model: {NOVA}\n"
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        f"bedrock:\n  region: {REGION}\nauxiliary:\n  compression:\n{route}  title_generation:\n{route}",
        encoding="utf-8")
    return wire


# --- stream frames -----------------------------------------------------------------------------

_delta_text = st.one_of(st.just(""), st.text(alphabet="abcxyz ", min_size=1, max_size=6))


@st.composite
def summary_frames(draw, *, complete=None):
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
    messageStop never becomes a summary, and the stream is closed on every exit."""
    events, content, text, complete = frames
    ticks = Ticks()
    seen_at_pull: list[int] = []
    stream = Stream(events, on_pull=lambda _i: seen_at_pull.append(len(ticks.progress)))
    wire.reset(lambda operation: (200, {"stream": stream}))
    with ticks.scope():
        if complete:
            reply = bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300,
                                                  on_progress=aux._bedrock_aux_progress)
            assert (reply.choices[0].message.content or "") == text
        else:
            with pytest.raises(EmptyStreamError):
                bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300,
                                              on_progress=aux._bedrock_aux_progress)
    assert [(op, timeout) for op, timeout, _body in wire.calls] == [("ConverseStream", 300)]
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
    wire.reset(lambda operation: (200, {"stream": stream}))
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
    bedrock_aux.reset(lambda operation: (200, {"stream": stream}))
    ticks = Ticks()
    with ticks.scope():
        response = aux.call_llm("compression", messages=MESSAGES, timeout=budget)
    expected = budget or aux._COMPRESSION_TIMEOUT_FLOOR_SECONDS
    assert [(op, timeout) for op, timeout, _body in bedrock_aux.calls] == [("ConverseStream", expected)]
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
    bedrock_aux.reset(lambda operation: (400, STREAM_DENIED) if operation == "ConverseStream" else (200, COMPLETE))
    response = aux.call_llm("compression", messages=MESSAGES, timeout=budget)
    assert response.choices[0].message.content == "complete"
    assert [(op, timeout) for op, timeout, _body in bedrock_aux.calls] == [("ConverseStream", budget),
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
    bedrock_aux.reset(lambda operation: (200, {"stream": stream}))
    with ticks.scope():
        response = asyncio.run(aux.async_call_llm("compression", messages=MESSAGES, timeout=450))
    assert response.choices[0].message.content == "handoff"
    assert [(op, timeout) for op, timeout, _body in bedrock_aux.calls] == [("ConverseStream", 450)]
    assert seen_at_pull[:4] == [0, 0, 1, 2]
    assert ticks.progress and threading.get_ident() not in set(ticks.progress)


def test_non_summary_task_keeps_converse_on_the_model_budget(bedrock_aux):
    """Only the summary route changes: another auxiliary task with no progress hook keeps one Converse
    on the model/provider budget (botocore's default here), whatever timeout it was given."""
    bedrock_aux.reset()
    response = aux.call_llm("title_generation", messages=MESSAGES, timeout=450)
    assert response.choices[0].message.content == "complete"
    assert [(op, timeout) for op, timeout, _body in bedrock_aux.calls] == [("Converse", BOTOCORE_DEFAULT_READ_TIMEOUT)]


def test_other_stream_errors_never_fall_back_to_converse(wire):
    """Only the streaming-permission denial downgrades; any other dispatch error surfaces unchanged."""
    wire.reset(lambda operation: (400, {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}))
    with pytest.raises(ClientError, match="ThrottlingException"):
        bedrock_adapter.call_converse(REGION, NOVA, MESSAGES, read_timeout=300, on_progress=aux._bedrock_aux_progress)
    assert [op for op, _timeout, _body in wire.calls] == ["ConverseStream"]
