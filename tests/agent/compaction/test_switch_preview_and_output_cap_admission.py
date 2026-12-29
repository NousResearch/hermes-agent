"""The ``/model`` warning previews the trigger the switch really installs, and the output-cap retry asks the
session before it compresses.

1. A switch replaces the compressor's output reservation with the INCOMING route's cap before it re-derives the
   trigger (``threshold x (window - reserved output)``). The preview used to keep the outgoing route's cap, so
   OpenRouter -> NVIDIA stayed silent at a session above NVIDIA's trigger, and a native-Gemini session switching
   away warned below the trigger it would actually have. The oracle here is the real ``switch_model`` on a twin
   agent: the warning appears exactly when the session is at or above the trigger the switched compressor holds.
2. An output-cap rejection (the input fits, input + max_tokens does not) clamps ``max_tokens`` and retries; the
   optional compaction pass it adds is admitted by the session's ``on_overflow`` verdict, so
   ``compression.enabled: false`` never sends a summary request. The oracle is a loopback summariser that counts
   the requests it receives.

Real owners throughout: real ``AIAgent`` objects (fenced or loopback hosts), the shipped ``switch_model``, the
real ``ContextCompressor``, the shipped guard and recovery entry points. No mocks, no patched functions, no
source reading.
"""

from __future__ import annotations

import json
import textwrap
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest
from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import strategies as st

from agent.compaction.output_reservation import switched_route_output_reservation
from agent.compaction.route_plan import hypothetical_route_plan, route_plan_for_agent
from agent.model_metadata import estimate_request_tokens_rough
from hermes_cli.context_switch_guard import merge_preflight_compression_warning
from hermes_cli.model_switch import ModelSwitchResult

_KEY = "test-key-1234567890"
# name -> (provider, model, base_url, api_mode). Each sends a different output cap when ``max_tokens`` is unset:
# Anthropic Messages the model's ceiling, a native Gemini endpoint the adapter's 65,535 default, NVIDIA its
# profile cap, OpenRouter none.
_ROUTES: dict[str, tuple[str, str, str, str]] = {
    "anthropic": ("anthropic", "claude-sonnet-4-5", "https://api.anthropic.com", "anthropic_messages"),
    "gemini_native": ("gemini", "gemma-3-27b-it", "https://generativelanguage.googleapis.com/v1beta", "chat_completions"),
    "openrouter": ("openrouter", "openai/gpt-4.1", "https://openrouter.ai/api/v1", "chat_completions"),
    "nvidia": ("nvidia", "meta/llama-3.1-8b-instruct", "https://integrate.api.nvidia.com/v1", "chat_completions"),
}
_NAMES = st.sampled_from(sorted(_ROUTES))
# Each example builds real agents: report the first failing example rather than shrink through dozens more.
_NO_SHRINK = (Phase.explicit, Phase.reuse, Phase.generate)
_SETTINGS = settings(max_examples=14, deadline=None, phases=_NO_SHRINK, suppress_health_check=[HealthCheck.too_slow])


def _isolated_home(mp: pytest.MonkeyPatch, homes: pytest.TempPathFactory) -> None:
    mp.setenv("HERMES_HOME", str(homes.mktemp("hermes_home")))


def _agent(route: str, max_tokens: int | None, **extra: Any) -> Any:
    from run_agent import AIAgent

    provider, model, base_url, _mode = _ROUTES[route]
    return AIAgent(api_key=_KEY, base_url=base_url, provider=provider, model=model, max_tokens=max_tokens,
                   quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], **extra)


def _result(route: str) -> ModelSwitchResult:
    provider, model, base_url, mode = _ROUTES[route]
    return ModelSwitchResult(success=True, new_model=model, target_provider=provider, api_key=_KEY,
                             base_url=base_url, api_mode=mode)


def _history(agent: Any, tokens: int) -> tuple[list[dict], int]:
    """A 30-row history (past the protected head and tail) near *tokens*, with its estimate as the guard
    measures it (the request estimate is the guard's input, not the oracle)."""
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(29)]
    rows.append({"role": "user", "content": "w " * max(0, 2 * tokens)})
    estimate = estimate_request_tokens_rough(
        rows, system_prompt=agent._cached_system_prompt or "", tools=agent.tools or None)
    return rows, int(estimate)


@_SETTINGS
@given(start=_NAMES, target=_NAMES, max_tokens=st.sampled_from([None, None, 4096]),
       offset=st.integers(-40_000, 40_000))
def test_the_switch_warning_fires_exactly_at_the_trigger_the_switch_installs(
    tmp_path_factory: pytest.TempPathFactory, start: str, target: str, max_tokens: int | None, offset: int,
):
    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        provider, model, base_url, mode = _ROUTES[target]
        # The oracle: a twin agent really switched; its compressor holds the trigger and reservation that apply.
        twin = _agent(start, max_tokens)
        twin.switch_model(model, provider, api_key=_KEY, base_url=base_url, api_mode=mode)
        after = twin.context_compressor
        trigger = after.threshold_tokens

        agent = _agent(start, max_tokens)
        before = (agent.model, agent.provider, agent.base_url, agent.api_mode, agent.context_compressor.max_tokens)
        # The incoming reservation is the switched compressor's, read without switching or writing the agent.
        incoming = switched_route_output_reservation(agent, model=model, provider=provider, base_url=base_url,
                                                     api_mode=mode)
        assert incoming == after.max_tokens
        assert (agent.model, agent.provider, agent.base_url, agent.api_mode,
                agent.context_compressor.max_tokens) == before
        # The hypothetical plan with that reservation describes the switched route's budget.
        plan = hypothetical_route_plan(context_window=after.context_length, threshold_percent=after.threshold_percent,
                                       threshold_tokens=trigger, output_reservation=incoming)
        assert plan.input_window == route_plan_for_agent(twin).input_window

        messages, estimate = _history(agent, max(0, trigger + offset))
        result = _result(target)
        merge_preflight_compression_warning(result, agent=agent, messages=messages)
        warned = "preflight compression" in (result.warning_message or "")
        assert warned is (estimate >= trigger), (start, target, max_tokens, estimate, trigger, result.warning_message)
        if warned:
            assert f"auto-compress at ~{trigger:,}" in result.warning_message
            assert f"allows {after.context_length:,}" in result.warning_message


# -- the CLI's gateway view -----------------------------------------------------------------------------------


@settings(max_examples=10, deadline=None, phases=_NO_SHRINK, suppress_health_check=[HealthCheck.too_slow])
@given(target=_NAMES, used=st.integers(1_000, 900_000))
def test_the_cli_gateway_view_warns_by_its_own_ratio_without_an_output_budget(
    tmp_path_factory: pytest.TempPathFactory, target: str, used: int,
):
    """The classic CLI runs a ``GatewayAgent`` whose engine is the gateway's usage view: no ``max_tokens``, no
    output budget. Its warning keeps the engine-ratio trigger (half the new window, floored at the minimum
    context) and never asks for a reservation, so a usage reading still produces the warning."""
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
    from hermes_cli.gateway_agent import GatewayAgent
    from hermes_cli.gateway_connection import GatewayConnection

    with pytest.MonkeyPatch.context() as mp:
        _isolated_home(mp, tmp_path_factory)
        # A real connection that never dials: the view only reads the session state it keeps in process.
        agent = GatewayAgent(connection=GatewayConnection(), session_id="s", model="openai/gpt-4.1",
                             provider="openrouter", base_url="https://openrouter.ai/api/v1", api_mode="chat_completions")
        agent.context_compressor.observe({"last_prompt_tokens": used, "context_length": 1_000_000})
        result = _result(target)
        merge_preflight_compression_warning(result, agent=agent)

        twin = _agent(target, None)  # the oracle for the window the switch resolves for the target
        window = twin.context_compressor.context_length
        trigger = min(max(int(window * 0.5), MINIMUM_CONTEXT_LENGTH), window)
        warned = "preflight compression" in (result.warning_message or "")
        assert warned is (used >= trigger), (target, used, trigger, result.warning_message)
        if warned:
            assert f"auto-compress at ~{trigger:,}" in result.warning_message


# -- output-cap retry ---------------------------------------------------------------------------------------------


@contextmanager
def _counting_summariser() -> Iterator[tuple[str, list[str]]]:
    """A loopback chat-completions endpoint that answers with a short summary and records each request."""
    seen: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            request = json.loads(self.rfile.read(length) or b"{}")
            if not self.path.endswith("/chat/completions"):  # metadata probes at agent build are not summaries
                self.send_error(404)
                return
            seen.append(json.dumps(request)[:200])
            body = json.dumps({
                "id": "cmpl-1", "object": "chat.completion", "created": 0, "model": "loopback-model",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "## Summary\nEarlier turns."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    finally:
        server.shutdown()
        server.server_close()


def _output_cap_recovery(agent: Any, rows: list[dict]) -> Any:
    from agent.turn_overflow import _Recovery

    return _Recovery(
        agent=agent, api_messages=list(rows), system_message="sys", active_system_prompt="sys",
        effective_task_id="t", api_call_count=1, max_compression_attempts=3, messages=list(rows),
        conversation_history=list(rows), approx_tokens=10_000, compression_attempts=0,
    )


@settings(max_examples=8, deadline=None, phases=_NO_SHRINK, suppress_health_check=[HealthCheck.too_slow])
@given(enabled=st.booleans(), available=st.integers(1_000, 60_000), turns=st.integers(30, 60))
def test_an_output_cap_retry_compresses_only_when_the_session_admits_it(
    tmp_path_factory: pytest.TempPathFactory, enabled: bool, available: int, turns: int,
):
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    error = f"max_tokens: 65536 > context_window: 200000 - input_tokens: 150000 = available_tokens: {available}"
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "w " * 300}
            for i in range(turns)]
    with pytest.MonkeyPatch.context() as mp, _counting_summariser() as (base_url, seen):
        _isolated_home(mp, tmp_path_factory)
        from run_agent import AIAgent

        agent = AIAgent(api_key=_KEY, base_url=base_url, provider="custom", model="loopback-model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
        agent.compression_enabled = enabled
        recovery, retry = _output_cap_recovery(agent, rows), TurnRetryState()
        verdict = _recover_context_length(recovery, retry, error)

        # Both ways the turn retries with a clamped output cap; it never ends on an output-cap error here.
        assert verdict.action == "break" and retry.restart_with_compressed_messages
        assert 1 <= agent._ephemeral_max_output_tokens <= available
        # The summary request leaves the process exactly when compaction is enabled.
        assert bool(seen) is enabled, (enabled, seen)
        if not enabled:
            assert recovery.messages == rows
            assert agent.context_compressor.compression_count == 0


# A third-party engine written against the older latch signature (no ``ignore_cooldown``), installed as a real
# user plugin. Its latch hook raises when the admission check reads it past the elective cooldown.
_LEGACY_LATCH_PLUGIN = textwrap.dedent('''
    from agent.context_engine import ContextEngine

    class LegacyLatchEngine(ContextEngine):
        @property
        def name(self):
            return "legacylatch"

        def update_from_response(self, usage):
            pass

        def should_compress(self, prompt_tokens=None):
            return False

        def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
            return messages

        def _automatic_compression_blocked(self):
            return False

        def _compression_block_reason(self):
            return None

    def register(ctx):
        ctx.register_context_engine(LegacyLatchEngine())
''')


@settings(max_examples=6, deadline=None, phases=_NO_SHRINK, suppress_health_check=[HealthCheck.too_slow])
@given(available=st.integers(200, 60_000), turns=st.integers(30, 50))
def test_an_admission_check_error_still_retries_on_the_clamped_output_cap(
    tmp_path_factory: pytest.TempPathFactory, available: int, turns: int,
):
    """Compaction is optional after an output-cap rejection: an engine whose latch hook raises inside the
    admission check must not end the turn; the retry on the clamped ``max_tokens`` still goes out."""
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState
    from run_agent import AIAgent

    error = f"max_tokens: 65536 > context_window: 200000 - input_tokens: 150000 = available_tokens: {available}"
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "w " * 300}
            for i in range(turns)]
    with pytest.MonkeyPatch.context() as mp:
        home = tmp_path_factory.mktemp("hermes_home")
        (home / "plugins" / "legacylatch").mkdir(parents=True)
        (home / "plugins" / "legacylatch" / "__init__.py").write_text(_LEGACY_LATCH_PLUGIN, encoding="utf-8")
        (home / "config.yaml").write_text("context:\n  engine: legacylatch\nplugins:\n  enabled: [legacylatch]\n",
                                          encoding="utf-8")
        mp.setenv("HERMES_HOME", str(home))
        agent = AIAgent(api_key=_KEY, base_url="http://127.0.0.1:9/v1", provider="custom", model="loopback-model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
        assert type(agent.context_compressor).__name__ == "LegacyLatchEngine"
        recovery, retry = _output_cap_recovery(agent, rows), TurnRetryState()
        verdict = _recover_context_length(recovery, retry, error)

        assert verdict.action == "break" and retry.restart_with_compressed_messages
        assert 1 <= agent._ephemeral_max_output_tokens <= available
        assert recovery.messages == rows
