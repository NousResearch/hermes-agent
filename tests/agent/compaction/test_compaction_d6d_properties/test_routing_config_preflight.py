"""Zero-mock properties for compaction routing, config and turn-start preflight on a real ``AIAgent``.

Every example routes a real ``AIAgent`` (or a real ``ContextCompressor`` / ``call_llm``) to loopback
``FakeLLMServer`` endpoints through a real ``config.yaml`` in the isolated ``HERMES_HOME``, and reads what reached
the wire, what the real config resolvers return, or what the agent's real ``status_callback`` received.

Properties:

1. Fallback activation (``_try_activate_fallback``) re-points the compressor at the fallback route: model,
   provider, key and endpoint follow it, the window is the one the fallback endpoint advertises (not the
   primary's configured window) and ``threshold_tokens == int(context_length * threshold_percent)``.
2. An authoritative ``auxiliary.compression`` task keeps every policy field (timeout, max_concurrency,
   extra_body) and drops every destination field, for any subset of conflicting route fields, so the main
   route resolves to itself; a truncated (``finish_reason=length``) aux summary is retried on the MAIN wire
   (main host, model and key, compression policy kept, no aux reasoning/route leak); the authoritative
   retry is never fast-lane-certified by the failed route's ``reasoning_effort: none`` (the plain task is).
3. ``compression.max_attempts`` sizes the turn-start preflight: an engine that keeps making >5% progress
   while staying over its threshold runs exactly N passes, and the real turn still completes.
4. Compression disabled: the overflow warning fires once per overflow episode (deduped across further
   overflows and across turn starts still over the window, multimodal content included), re-arms only when a
   turn starts back under the window, names ``compression.enabled: false`` and the window with thousands
   separators; the real pre-API site emits it on an over-window turn.
5. A preflight pass that reclaims nothing fails closed with ``/new`` guidance iff the request exceeds the
   model window; a fitting request, an unresolvable window (0) or a transient block (a real recorded
   summary cooldown) is blocked and sent as-is. An over-window pre-commit wait is bounded by ONE idle
   budget, a fitting request keeps the full ceiling.
6. Growth keeps the chat: a compaction pass that grows the transcript never replaces a chat that fits, and
   overflow recovery that brings a pasted turn under the window sends it instead of ``compression_exhausted``
   (a paste that can never fit still ends the turn exhausted).

Stand-ins (each at a boundary, never inside the decision under test):

* ``FakeLLMServer`` loopback providers (the shared ``fake_llm`` fixture, which also zeroes the aux transient
  retry backoff, plus one module-scoped second server for the fallback / auxiliary route).
* ``_C2Engine``: a real ``ContextEngine`` subclass whose ``compress`` trims every text row to a generated
  fraction (``keep=1`` reclaims nothing); ``_C2GrowingCompressor``: a real ``ContextCompressor`` subclass whose
  ``compress`` calls ``super()`` and grows the result on its second pass. Both are bound with
  ``agent.context_compressor = engine``.
* ``ConfigStore.active().invalidate()`` after each config write: a cold-start reset of the in-process config
  cache so each example reads its own ``config.yaml``.
* The idle-budget property passes a test-owned worker callable that keeps touching the real fence's progress.
* The transient-block cell records a real summary-failure cooldown on a real compressor
  (``_record_compression_failure_cooldown``) and drives the production ``_run_preflight_passes`` directly
  (the turn-start verdict would otherwise skip passes during the cooldown, which is not the branch under test).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.auxiliary_client import _resolve_task_provider_model, call_llm
from agent.auxiliary_task_config import _get_auxiliary_task_config, authoritative_auxiliary_task
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.conversation_compression import run_compress_context_with_progress_timeout
from agent.compaction.turn.preflight_flow import CompactionOutcome, _run_preflight_passes, run_turn_start_compaction
from agent.context_engine import ContextEngine
from agent.turn_context import PreflightCompressionTimedOut, _preflight_request_tokens
from hermes_cli.config_store import ConfigStore
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Text

_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)  # real agents + loopback: no shrink replays


def _c2_settings(n: int) -> settings:
    return settings(max_examples=n, deadline=None, phases=_PHASES,
                    suppress_health_check=[HealthCheck.function_scoped_fixture])


_ROUTE_FIELDS = ("provider", "model", "base_url", "api_key", "api_mode", "key_env", "api_key_env", "reasoning_effort")
_WINDOW = 128_000  # what FakeLLMServer advertises for MODEL_ID
_BIG = [{"role": ("user", "assistant")[i % 2], "content": f"m{i} " + "w " * 15_000} for i in range(10)]  # ~78K tokens
_SMALL = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


@pytest.fixture(scope="module")
def c2_second_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


def _c2_config(hermes_home: Any, data: dict[str, Any], *, replace: tuple[str, ...] = ()) -> None:
    """Write ``data`` into the real ``config.yaml``; ``replace`` names dotted blocks overwritten wholesale."""
    for dotted in replace:
        head, _, tail = dotted.partition(".")
        hermes_home.write_config({head: {tail: None}} if tail else {head: None})
    hermes_home.write_config(data)
    ConfigStore.active().invalidate()


def _c2_agent(srv: FakeLLMServer, *, model: str = MODEL_ID, api_key: str = "sk-main", **kwargs: Any):
    from run_agent import AIAgent

    return AIAgent(base_url=srv.base_url, api_key=api_key, provider="custom", model=model, quiet_mode=True,
                   skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"], **kwargs)


class _C2Engine(ContextEngine):
    """A real plugin engine: compresses at ``threshold_tokens``; ``compress`` keeps ``keep`` of every text row."""

    def __init__(self, *, context_length: int, threshold_tokens: int, keep: float) -> None:
        self.context_length, self.threshold_tokens, self.keep = context_length, threshold_tokens, keep
        self.calls: list[int | None] = []

    @property
    def name(self) -> str:
        return "c2-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return (prompt_tokens or 0) >= self.threshold_tokens

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls.append(current_tokens)
        if self.keep >= 1:
            return messages
        return [dict(m, content=m["content"][: int(len(m["content"]) * self.keep)])
                if isinstance(m.get("content"), str) else m for m in messages]


def _c2_turn_start(agent: Any, history: list[dict[str, Any]]) -> CompactionOutcome:
    messages = [*history, {"role": "user", "content": "and now?"}]
    return run_turn_start_compaction(
        agent, messages=messages, system_message="sys", active_system_prompt="sys", conversation_history=history,
        current_turn_user_idx=len(history), user_message="and now?", effective_task_id="c2-task")


# -- 1. fallback activation re-points the compressor ----------------------------------------------------------


@_c2_settings(2)
@given(threshold=st.sampled_from((0.5, 0.6, 0.75, 0.85)), primary_window=st.integers(200_000, 1_000_000),
       fb_key=st.text("abcdefXYZ0123456789", min_size=6, max_size=24).map(lambda s: f"sk-fb-{s}"))
def test_fallback_activation_rebinds_the_compressor_to_the_fallback_route(
    fake_llm, hermes_home, c2_second_llm, threshold, primary_window, fb_key,
):
    _c2_config(hermes_home, {"model": {"default": "primary-model", "context_length": primary_window},
                             "compression": {"threshold": threshold}})
    agent = _c2_agent(fake_llm, model="primary-model", fallback_model={
        "provider": "custom", "model": MODEL_ID, "base_url": c2_second_llm.base_url, "api_key": fb_key})
    before = agent.context_compressor
    before.provider = "openrouter"  # Distinguish a stale compressor route from the custom fallback.
    assert (before.model, before.context_length) == ("primary-model", primary_window)

    assert agent._try_activate_fallback() is True

    c = agent.context_compressor
    assert (c.model, c.provider, c.api_key) == (MODEL_ID, "custom", fb_key)
    assert c.base_url == agent.base_url and c.base_url.rstrip("/") == c2_second_llm.base_url
    assert c.context_length == _WINDOW  # advertised by the fallback endpoint, not the primary's configured window
    assert c.threshold_tokens == int(_WINDOW * c.threshold_percent)


# -- 2. authoritative auxiliary compression routing -----------------------------------------------------------

_CONFLICTING = {"provider": "google", "model": "aux-model", "base_url": "https://aux.invalid/v1", "api_key": "aux-key",
                "api_mode": "responses", "key_env": "AUX_KEY_ENV", "api_key_env": "AUX_KEY_ENV2",
                "reasoning_effort": "high"}


@_c2_settings(2)
@given(route=st.sets(st.sampled_from(_ROUTE_FIELDS), min_size=1), timeout=st.integers(31, 900),
       concurrency=st.integers(1, 8), trace=st.text("abcdef-", min_size=1, max_size=12))
@example(route=set(_ROUTE_FIELDS), timeout=417, concurrency=2, trace="kept-policy")
def test_authoritative_compression_task_keeps_policy_and_drops_every_route_field(
    hermes_home, route, timeout, concurrency, trace,
):
    block = {k: _CONFLICTING[k] for k in route} | {
        "timeout": timeout, "max_concurrency": concurrency, "extra_body": {"trace": trace}}
    _c2_config(hermes_home, {"auxiliary": {"compression": block}}, replace=("auxiliary.compression",))
    task = authoritative_auxiliary_task("compression")

    plain = _get_auxiliary_task_config("compression")
    assert all(plain[k] == _CONFLICTING[k] for k in route)  # the config really carries the conflicting route
    effective = _get_auxiliary_task_config(task)
    assert (effective["timeout"], effective["max_concurrency"], effective["extra_body"]) == (
        timeout, concurrency, {"trace": trace})
    assert not set(_ROUTE_FIELDS) & set(effective)
    assert _resolve_task_provider_model(task, provider="openrouter", model="main-model", api_key="main-key") == (
        "openrouter", "main-model", None, "main-key", None)


@_c2_settings(1)
@pytest.mark.parametrize("aux_mode", ["chat_completions", "responses"])
@given(extras=st.sets(st.sampled_from(("reasoning_effort", "key_env"))), trace=st.text("abcdef", min_size=1, max_size=8))
def test_truncated_aux_summary_retries_on_the_complete_main_route(
    fake_llm, hermes_home, c2_second_llm, aux_mode, extras, trace,
):
    aux = c2_second_llm
    aux.reset(aux=lambda _req: Text("partial summary", finish_reason="length"))
    fake_llm.reset(aux=lambda _req: Text("complete summary via main model"))
    block = {"provider": "custom", "model": "aux-model", "base_url": aux.base_url, "api_key": "aux-key",
             "api_mode": aux_mode, "extra_body": {"trace": trace}} | {k: _CONFLICTING[k] for k in extras}
    _c2_config(hermes_home, {"auxiliary": {"compression": block}}, replace=("auxiliary.compression",))
    compressor = ContextCompressor(model="main-model", provider="custom", base_url=fake_llm.base_url,
                                   api_key="main-key", quiet_mode=True, config_context_length=100_000)

    summary = compressor._generate_summary([{"role": "user", "content": "preserve this task"},
                                            {"role": "assistant", "content": "working on it"}])

    assert summary is not None and "complete summary via main model" in summary
    assert aux.requests and {r["auth"] for r in aux.requests} == {"Bearer aux-key"}  # the aux route ran first
    (retry,) = fake_llm.requests
    assert retry["path"] == "/v1/chat/completions" and retry["auth"] == "Bearer main-key"
    body = retry["body"]
    assert body["model"] == "main-model" and body["trace"] == trace  # main destination, compression policy kept
    assert "reasoning_effort" not in body and "reasoning" not in body


@pytest.mark.parametrize("authoritative", [True, False], ids=["authoritative-retry", "plain-task"])
@pytest.mark.parametrize("disabled_effort", ["none", False])
def test_main_retry_is_never_fast_lane_certified_by_the_failed_aux_reasoning(
    fake_llm, hermes_home, authoritative, disabled_effort,
):
    _c2_config(hermes_home, {"auxiliary": {"compression": {
        "provider": "openrouter", "model": "main-model", "base_url": "https://aux.invalid/v1",
        "reasoning_effort": disabled_effort}}}, replace=("auxiliary.compression",))
    task = authoritative_auxiliary_task("compression") if authoritative else "compression"
    call_llm(task=task, provider="openrouter", model="main-model", base_url=fake_llm.base_url, api_key="main-key",
             messages=[{"role": "user", "content": "summarize"}])
    (request,) = fake_llm.requests
    certified = "reasoning" in request["body"] or "reasoning_effort" in request["body"]
    assert certified is (not authoritative)  # the plain task proves this route would certify the fast lane


# -- 3. compression.max_attempts sizes the turn-start preflight ------------------------------------------------


@_c2_settings(1)
@pytest.mark.parametrize("max_attempts", [1, 4, 6])
@given(keep=st.floats(0.85, 0.92))
def test_turn_start_preflight_runs_exactly_the_configured_number_of_passes(fake_llm, hermes_home, max_attempts, keep):
    _c2_config(hermes_home, {"compression": {"enabled": True, "max_attempts": max_attempts}})
    history = [{"role": ("user", "assistant")[i % 2], "content": f"msg {i} " + "w " * 1_000} for i in range(60)]
    agent = _c2_agent(fake_llm)
    assert agent.max_compression_attempts == max_attempts
    engine = agent.context_compressor = _C2Engine(context_length=_WINDOW, threshold_tokens=10_000, keep=keep)

    out = _c2_turn_start(agent, history)

    assert len(engine.calls) == max_attempts and out.compressed
    assert all(b < a * 0.95 for a, b in zip(engine.calls, engine.calls[1:]))  # every pass was real progress
    if max_attempts == 6:  # the full turn still runs and answers after the capped preflight
        assert agent.run_conversation("hello", conversation_history=history)["completed"] is True


# -- 4. uncompressed context guardrail -------------------------------------------------------------------------

_TURNS = {
    "under": _SMALL,
    "over": [{"role": ("user", "assistant")[i % 2], "content": f"m{i} " + "w " * 15_000} for i in range(10)],  # ~78K
    "mm-under": [{"role": "user", "content": [{"type": "text", "text": "look at this"}, _IMAGE]}, *_SMALL],
    "mm-over": [{"role": "user", "content": [{"type": "text", "text": "x" * 400_000}, _IMAGE]}, *_SMALL],
}


def _c2_uncompressed_agent(fake_llm, hermes_home, window: int):
    _c2_config(hermes_home, {"compression": {"enabled": False}, "model": {"context_length": window}})
    warnings: list[str] = []
    agent = _c2_agent(fake_llm, status_callback=lambda kind, msg, **_kw: kind == "warn" and warnings.append(str(msg)))
    assert agent.compression_enabled is False and agent.context_compressor.context_length == window
    return agent, warnings


_C2_EPISODE = [("overflow", 90_000), ("overflow", 95_000), ("turn", "over"), ("overflow", 96_000),
               ("turn", "mm-over"), ("overflow", 97_000), ("turn", "under"), ("overflow", 98_000),
               ("turn", "mm-under"), ("overflow", 99_000)]  # every branch: dedup, survive, re-arm, multimodal


@_c2_settings(1)
@given(window=st.sampled_from((64_000, 72_000)), ops=st.lists(st.one_of(
    st.tuples(st.just("overflow"), st.integers(100_000, 300_000)),
    st.tuples(st.just("turn"), st.sampled_from(tuple(_TURNS))),
), min_size=3, max_size=9))
@example(window=64_000, ops=_C2_EPISODE)
def test_uncompressed_overflow_warns_once_per_episode_and_rearms_only_under_the_window(
    fake_llm, hermes_home, window, ops,
):
    agent, warnings = _c2_uncompressed_agent(fake_llm, hermes_home, window)
    armed = True
    for op, arg in ops:
        before = len(warnings)
        if op == "overflow":
            agent._warn_uncompressed_context_overflow(arg, window)
            assert len(warnings) - before == int(armed)
            if armed:
                assert "compression.enabled: false" in warnings[-1]
                assert f"{window:,} tokens" in warnings[-1] and f"{arg:,}" in warnings[-1]
            armed = False
        else:
            _c2_turn_start(agent, _TURNS[arg])
            assert len(warnings) == before  # turn start only re-arms, never warns
            armed = armed or not arg.endswith("over")


def test_uncompressed_over_window_turn_warns_from_the_pre_api_site(fake_llm, hermes_home):
    agent, warnings = _c2_uncompressed_agent(fake_llm, hermes_home, 64_000)
    assert agent.run_conversation("next?", conversation_history=_BIG)["completed"] is True
    (warning,) = warnings
    assert "compression.enabled: false" in warning and "64,000 tokens" in warning


# -- 5. over-window compaction fails closed --------------------------------------------------------------------


@_c2_settings(1)
@pytest.mark.parametrize("cell", ["over-window", "within-window", "unknown-window", "transient-block"])
@given(window=st.integers(64_000, 72_000), rows=st.integers(10, 12))
def test_no_progress_preflight_fails_closed_only_when_the_request_exceeds_the_window(
    fake_llm, hermes_home, cell, window, rows,
):
    history = [{"role": ("user", "assistant")[i % 2], "content": f"m{i} " + "w " * 15_000} for i in range(rows)]
    agent = _c2_agent(fake_llm)
    if cell == "transient-block":
        compressor = agent.context_compressor = ContextCompressor(
            model=MODEL_ID, provider="custom", base_url=fake_llm.base_url, api_key="sk-main", quiet_mode=True,
            config_context_length=window)
        compressor._record_compression_failure_cooldown(600, "summary provider unavailable")
        out = CompactionOutcome(messages=[*history, {"role": "user", "content": "go"}], active_system_prompt="sys",
                                conversation_history=history, current_turn_user_idx=rows)
        tokens = _preflight_request_tokens(agent, out.messages, "sys")  # the figure the pass loop re-measures
        assert tokens > window
        _run_preflight_passes(agent, out, compressor, tokens, "sys", "c2-task")
        assert out.blocked is True and agent._compression_blocked_transient.startswith("cooldown")
        return
    ctx = {"over-window": window, "within-window": 1_000_000, "unknown-window": 0}[cell]
    engine = agent.context_compressor = _C2Engine(context_length=ctx, threshold_tokens=3_000, keep=1.0)
    if cell == "over-window":
        with pytest.raises(PreflightCompressionTimedOut, match=f"vs {window:,}.*Start a new session with /new"):
            _c2_turn_start(agent, history)
    else:
        assert _c2_turn_start(agent, history).blocked is True
    assert len(engine.calls) == 1  # one pass reclaimed nothing; no further pass ran


@settings(max_examples=1, deadline=None, phases=_PHASES)
@pytest.mark.parametrize("exceeds", [True, False], ids=["over-window", "fits"])
@given(idle=st.sampled_from((0.3, 0.4)))
def test_over_window_wait_is_bounded_by_one_idle_budget(exceeds, idle):
    msgs, ceiling = [{"role": "user", "content": "x"}], 2.0

    def trickle(fence):  # streams progress every 50 ms: never idle, never commits
        end = time.monotonic() + 5
        while time.monotonic() < end and not (fence.is_cancelled or fence.deadline_exceeded):
            fence.touch_progress()
            time.sleep(0.05)
        return msgs, ""

    started = time.monotonic()
    result = run_compress_context_with_progress_timeout(
        worker=trickle, messages=msgs, system_prompt_fallback="sys", idle_timeout_seconds=idle,
        total_ceiling_seconds=ceiling, request_exceeds_window=exceeds, stall_fallback=False)
    waited = time.monotonic() - started
    assert result[0] is msgs
    assert (waited < idle + 1.0) if exceeds else (waited >= ceiling - 0.1)


# -- 6. growth keeps the chat ----------------------------------------------------------------------------------


def _c2_tokens(body: dict[str, Any]) -> int:
    return len(json.dumps(body["messages"])) // 4


_GROWTH_HISTORY = [{"role": role, "content": "word " * 2000} for _ in range(10) for role in ("user", "assistant")]
_PASTE = "PASTE-MARK " + "word " * 72_000  # with the history over the window; under it once compacted


class _C2GrowingCompressor(ContextCompressor):
    """The shipped compressor; its second pass returns a transcript LARGER than its input."""

    passes: list[int]

    def compress(self, messages, *args, **kwargs):
        self.passes.append(len(messages))
        out = super().compress(messages, *args, **kwargs)
        if len(self.passes) == 1:
            return out
        return [*out, {"role": "assistant", "content": "ok"}, {"role": "user", "content": _PASTE}]


def test_a_growing_pass_never_replaces_a_chat_that_has_no_store(fake_llm):
    fake_llm.reset(prompt_tokens_fn=_c2_tokens)
    agent = _c2_agent(fake_llm, model="test-model")
    stock = agent.context_compressor
    growing = agent.context_compressor = _C2GrowingCompressor(
        model=stock.model, threshold_percent=stock.threshold_percent, protect_first_n=stock.protect_first_n,
        protect_last_n=stock.protect_last_n, summary_target_ratio=stock.summary_target_ratio, quiet_mode=True,
        base_url=stock.base_url, api_key=stock.api_key, config_context_length=stock.context_length,
        provider=stock.provider, api_mode=stock.api_mode)
    growing.passes = []
    chat = agent.run_conversation("start", conversation_history=_GROWTH_HISTORY)["messages"]
    assert growing.passes == []

    result = agent.run_conversation(_PASTE, conversation_history=chat)

    assert len(growing.passes) >= 2
    assert not result.get("compression_exhausted"), result["final_response"]
    # One request per turn; the paste reaches the model exactly once (never the grown copy).
    assert [json.dumps(b["messages"]).count("PASTE-MARK") for b in fake_llm.main_requests()] == [0, 1]


@_c2_settings(1)
@pytest.mark.parametrize("fits", [True, False], ids=["fits-after-recovery", "never-fits"])
@given(words=st.data())
def test_overflow_recovery_sends_a_chat_that_fits_the_window(fake_llm, fits, words):
    n = words.draw(st.integers(66_000, 76_000) if fits else st.integers(120_000, 135_000), label="paste_words")
    paste = ("PASTE-MARK " if fits else "") + "word " * n

    def model(record):
        size = _c2_tokens(record["body"])
        return Text("answer") if size <= _WINDOW else Error(
            400, f"This model's maximum context length is {_WINDOW} tokens. However, your messages resulted in {size} tokens.")

    # No usage on record: the estimate is not acted on and the provider is the first to say "too long".
    fake_llm.reset(script=model, prompt_tokens_fn=_c2_tokens)
    result = _c2_agent(fake_llm, model="test-model").run_conversation(paste, conversation_history=_GROWTH_HISTORY)

    assert bool(result.get("compression_exhausted")) is not fits
    assert (result["final_response"] == "answer") is fits
