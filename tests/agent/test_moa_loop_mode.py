from types import SimpleNamespace

import pytest

from run_agent import AIAgent


def _response(content="done", *, tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=None, model="fake-model")


def test_moa_virtual_provider_aggregator_is_actor(monkeypatch, tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
moa:
  default_preset: review
  presets:
    review:
      reference_models:
        - provider: openai-codex
          model: gpt-5.5
      aggregator:
        provider: openrouter
        model: anthropic/claude-opus-4.8
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    calls = []

    def fake_call_llm(**kwargs):
        calls.append(kwargs)
        if kwargs["task"] == "moa_reference":
            return _response("reference advice")
        return _response("aggregator acted")

    monkeypatch.setattr("agent.moa_loop.call_llm", fake_call_llm)

    agent = AIAgent(
        api_key="moa-virtual-provider",
        base_url="http://127.0.0.1/v1",
        model="review",
        provider="moa",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["file"],
        max_iterations=1,
    )
    monkeypatch.setattr(
        agent,
        "_create_request_openai_client",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("MoA calls must use MoAClient, not a request OpenAI client")
        ),
    )

    result = agent.run_conversation("solve this")

    assert result["final_response"] == "aggregator acted"
    assert agent.base_url == "moa://local"
    assert [(c["task"], c["provider"], c["model"]) for c in calls] == [
        ("moa_reference", "openai-codex", "gpt-5.5"),
        ("moa_aggregator", "openrouter", "anthropic/claude-opus-4.8"),
    ]
    assert calls[1]["tools"] is not None


def test_moa_runtime_provider_uses_virtual_endpoint():
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested="moa", target_model="review")

    assert runtime["provider"] == "moa"
    assert runtime["base_url"] == "moa://local"
    assert runtime["api_key"] == "moa-virtual-provider"


def test_moa_primary_restore_rebuilds_virtual_facade(monkeypatch, tmp_path):
    """MoA sessions must restore from fallback without constructing OpenAI().

    Regression for a long-lived MoA session that failed over to a real provider:
    the next turn restored provider/model to MoA but tried to rebuild the shared
    client from MoA's empty client_kwargs, raising "api_key client option must be
    set" and then "Failed to recreate closed OpenAI client".
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
moa:
  default_preset: review
  presets:
    review:
      reference_models:
        - provider: openai-codex
          model: gpt-5.5
      aggregator:
        provider: openrouter
        model: anthropic/claude-opus-4.8
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    agent = AIAgent(
        api_key="moa-virtual-provider",
        base_url="moa://local",
        model="review",
        provider="moa",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["file"],
        max_iterations=1,
    )
    primary_client = agent.client

    def fail_openai_rebuild(*_args, **_kwargs):
        raise AssertionError("MoA restore must not build a real OpenAI client")

    monkeypatch.setattr(agent, "_create_openai_client", fail_openai_rebuild)
    agent._fallback_activated = True
    agent.provider = "zai"
    agent.model = "glm-5.2"
    agent.base_url = "https://api.z.ai/api/coding/paas/v4"
    agent.api_key = "fallback-key"
    agent._client_kwargs = {"api_key": "fallback-key", "base_url": agent.base_url}
    agent.client = SimpleNamespace(close=lambda: None, _client=SimpleNamespace(is_closed=True))

    assert agent._restore_primary_runtime() is True
    assert agent.provider == "moa"
    assert agent.model == "review"
    assert agent.client is not primary_client
    assert hasattr(agent.client.chat, "completions")
    assert agent._fallback_activated is False


def test_moa_restored_facade_still_emits_reference_events(monkeypatch, tmp_path):
    """A restored MoA facade must keep the reference_callback relay wired.

    Regression for the naive-rebuild flaw in the original #53802 approach:
    ``MoAClient(preset)`` without ``reference_callback`` restores a *working*
    facade that silently stops emitting ``moa.reference``/``moa.aggregating``
    display events for the rest of the session. The shared ``build_moa_facade``
    factory rewires the relay to ``agent.tool_progress_callback`` on restore.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
moa:
  default_preset: review
  presets:
    review:
      reference_models:
        - provider: openai-codex
          model: gpt-5.5
      aggregator:
        provider: openrouter
        model: anthropic/claude-opus-4.8
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    agent = AIAgent(
        api_key="moa-virtual-provider",
        base_url="moa://local",
        model="review",
        provider="moa",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["file"],
        max_iterations=1,
    )

    # Simulate a fallback to a real provider, then restore.
    agent._fallback_activated = True
    agent.provider = "zai"
    agent.model = "glm-5.2"
    agent.base_url = "https://api.z.ai/api/coding/paas/v4"
    agent.api_key = "fallback-key"
    agent._client_kwargs = {"api_key": "fallback-key", "base_url": agent.base_url}
    agent.client = SimpleNamespace(close=lambda: None, _client=SimpleNamespace(is_closed=True))
    assert agent._restore_primary_runtime() is True

    # The relay reads tool_progress_callback at emit time — attach a recorder
    # and fire the facade's internal _emit exactly as the fan-out does.
    events = []

    def record_progress(event, *args, **kwargs):
        events.append((event, args, kwargs))

    agent.tool_progress_callback = record_progress
    completions = agent.client.chat.completions
    assert completions.reference_callback is not None, (
        "restored MoA facade lost its reference_callback relay"
    )
    completions._emit(
        "moa.reference", index=0, count=1, label="openai-codex/gpt-5.5", text="advice"
    )
    completions._emit("moa.aggregating", aggregator="openrouter", ref_count=1)

    assert [e[0] for e in events] == ["moa.reference", "moa.aggregating"]
    ref_event = events[0]
    assert ref_event[1][0] == "openai-codex/gpt-5.5"
    assert ref_event[1][1] == "advice"
    assert ref_event[2] == {"moa_index": 0, "moa_count": 1}


def test_moa_generic_client_rebuild_preserves_virtual_facade(monkeypatch, tmp_path):
    """Generic client replacement must not install a native OpenAI client.

    Credential rotation and timeout/dead-connection recovery call the shared
    replacement helper. If it rebuilds from stale fallback ``_client_kwargs``,
    the next prepared MoA request leaks its private kwarg into the OpenAI SDK.
    """
    from agent.chat_completion_helpers import _dispatch_nonstreaming_api_request
    from agent.moa_loop import MoAClient

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
moa:
  default_preset: review
  presets:
    review:
      reference_models:
        - provider: openai-codex
          model: gpt-5.5
      aggregator:
        provider: openrouter
        model: anthropic/claude-opus-4.8
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    agent = AIAgent(
        api_key="moa-virtual-provider",
        base_url="moa://local",
        model="review",
        provider="moa",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["file"],
        max_iterations=1,
    )
    original_client = agent.client
    agent._client_kwargs = {
        "api_key": "stale-fallback-key",
        "base_url": "https://relay.example/v1",
    }
    monkeypatch.setattr(
        agent,
        "_create_openai_client",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("MoA replacement must rebuild its facade")
        ),
    )

    assert agent._replace_primary_openai_client(reason="credential_rotation") is True
    assert isinstance(agent.client, MoAClient)
    assert agent.client is not original_client

    captured = {}

    def accept_prepared(prepared, api_kwargs):
        captured["prepared"] = prepared
        captured["api_kwargs"] = api_kwargs
        return "aggregated"

    monkeypatch.setattr(
        agent.client.chat.completions,
        "_call_prepared_aggregator",
        accept_prepared,
    )
    prepared = {"messages": [], "guidance": "advice"}
    result = _dispatch_nonstreaming_api_request(
        agent,
        {
            "model": "review",
            "messages": [],
            "_moa_prepared_request": prepared,
        },
        make_client=lambda *_args, **_kwargs: pytest.fail(
            "MoA dispatch must not build a request-local OpenAI client"
        ),
    )

    assert result == "aggregated"
    assert captured["prepared"] is prepared
    assert "_moa_prepared_request" not in captured["api_kwargs"]
















def test_call_llm_extra_headers_reach_transport_create(monkeypatch):
    """extra_headers must reach the SDK client's create() kwargs.

    Transport-boundary regression for #60293: mocking call_llm proves nothing
    about delivery — this asserts the header survives call_llm's request
    building and lands in the kwargs handed to chat.completions.create().
    """
    from types import SimpleNamespace

    from agent import auxiliary_client as ac

    captured = {}

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _response("ok")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions()),
        base_url="https://api.githubcopilot.com",
    )
    monkeypatch.setattr(
        ac,
        "_resolve_task_provider_model",
        lambda *a, **k: (
            "copilot",
            "claude-sonnet-4.6",
            "https://api.githubcopilot.com",
            "copilot-token",
            "chat_completions",
        ),
    )
    monkeypatch.setattr(ac, "_get_cached_client", lambda *a, **k: (fake_client, "claude-sonnet-4.6"))
    monkeypatch.setattr(ac, "_validate_llm_response", lambda resp, task, **_kw: resp)

    ac.call_llm(
        provider="copilot",
        model="claude-sonnet-4.6",
        messages=[{"role": "user", "content": "hi"}],
        extra_headers={"x-initiator": "user"},
    )

    assert captured.get("extra_headers") == {"x-initiator": "user"}
    # And it must not leak into unrelated request fields.
    assert "x-initiator" not in captured.get("extra_body", {}) if captured.get("extra_body") else True


def test_retry_same_provider_sync_preserves_extra_headers(monkeypatch):
    """The same-provider retry rebuild must carry extra_headers through.

    Regression for #60293's follow-up: a credential-refresh/pool-rotation
    retry rebuilds the request kwargs from scratch — without forwarding
    extra_headers, the retried Copilot advisor call silently loses its
    ``x-initiator: user`` attribution and can be rejected.
    """
    from types import SimpleNamespace

    from agent import auxiliary_client as ac

    captured = {}

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _response("retried ok")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions()),
        base_url="https://api.githubcopilot.com",
    )
    monkeypatch.setattr(ac, "_get_cached_client", lambda *a, **k: (fake_client, "claude-sonnet-4.6"))
    monkeypatch.setattr(ac, "_validate_llm_response", lambda resp, task, **_kw: resp)

    ac._retry_same_provider_sync(
        task=None,
        resolved_provider="copilot",
        resolved_model="claude-sonnet-4.6",
        resolved_base_url="https://api.githubcopilot.com",
        resolved_api_key="copilot-token",
        resolved_api_mode="chat_completions",
        main_runtime=None,
        final_model="claude-sonnet-4.6",
        messages=[{"role": "user", "content": "hi"}],
        temperature=None,
        max_tokens=None,
        tools=None,
        effective_timeout=30.0,
        effective_extra_body={},
        reasoning_config=None,
        extra_headers={"x-initiator": "user"},
    )

    assert captured.get("extra_headers") == {"x-initiator": "user"}






def test_reference_messages_drops_system_but_renders_tools_as_text():
    """System prompt is dropped, but tool calls + results are RENDERED as text.

    A reference must see what the agent did (tool calls) and what came back
    (tool results) to give an informed judgement — so neither is stripped. They
    are flattened to text so the view carries zero tool-role messages / no
    tool_calls arrays (strict providers reject those), while the reference
    still has the full picture. The view ends on a user turn.
    """
    from agent.moa_loop import _reference_messages

    messages = [
        {"role": "system", "content": "huge hermes system prompt"},
        {"role": "user", "content": "do the thing"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "tool result"},
        {"role": "assistant", "content": "here is my answer"},
    ]

    view = _reference_messages(messages)

    # Wire-format safety: only user/assistant text, no tool roles / tool_calls.
    assert all(m["role"] in ("user", "assistant") for m in view)
    assert all("tool_calls" not in m for m in view)
    # System prompt is gone.
    assert all("huge hermes system prompt" not in m["content"] for m in view)
    # The agent's action and the tool result are PRESERVED as text.
    joined = "\n".join(m["content"] for m in view)
    assert "[called tool: f(" in joined
    assert "[tool result: tool result]" in joined
    assert "here is my answer" in joined
    # Ends on a user turn (advisory request appended after the final assistant).
    assert view[-1]["role"] == "user"


def test_reference_view_keeps_the_data_use_requirement_of_a_folded_tool_result():
    from agent.message_metadata import data_use_requirement
    from agent.moa_loop import _reference_messages

    messages = [
        {"role": "user", "content": "read my mail"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "inbox", "data_use": ["no_training"]},
    ]

    assert data_use_requirement(_reference_messages(messages)) == {"no_training"}


def test_max_iterations_summary_keeps_the_data_use_requirement_on_every_moa_slot(monkeypatch, tmp_path):
    from agent.chat_completion_helpers import handle_max_iterations
    from agent.message_metadata import data_use_requirement

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "moa:\n  default_preset: review\n  presets:\n    review:\n"
        "      reference_models:\n        - provider: nous\n          model: ref-model\n"
        "      aggregator:\n        provider: nous\n        model: agg-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    calls = []

    def fake_call_llm(**kwargs):
        calls.append((kwargs["task"], data_use_requirement(kwargs["messages"])))
        return _response("summary")

    monkeypatch.setattr("agent.moa_loop.call_llm", fake_call_llm)
    agent = AIAgent(
        api_key="moa-virtual-provider", base_url="moa://local", model="review", provider="moa",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["file"], max_iterations=1,
    )
    messages = [
        {"role": "user", "content": "read my mail"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "inbox", "data_use": ["no_training"]},
    ]

    assert handle_max_iterations(agent, messages, 1) == "summary"
    assert calls == [("moa_reference", {"no_training"}), ("moa_aggregator", {"no_training"})]


def test_summary_receipt_includes_the_final_aggregator_route(monkeypatch):
    from agent import chat_completion_helpers as helpers
    from agent.where_ran import Verdict, receipt

    agent = _moa_settle_agent("summary-route-test")
    agent.client = SimpleNamespace(last_aggregator_route=None)
    agent.max_iterations, agent.api_mode, agent.suppress_status_output = 1, "chat_completions", True

    def attempt(retry):
        agent.client.last_aggregator_route = {"model": "actual", "base_url": (
            "https://cloud.example/v1" if retry else "http://127.0.0.1:11434/v1")}
        return "summary" if retry else ""

    monkeypatch.setattr(helpers, "_iteration_summary_api_messages", lambda *_: [])
    monkeypatch.setattr(helpers, "_chat_summary_attempt", lambda *_: attempt)
    assert helpers.handle_max_iterations(agent, [], 1) == "summary"
    result = receipt(agent.session_id)
    assert result.verdict is Verdict.CLOUD
    assert sorted((s.host, s.failed) for s in result.steps) == [("127.0.0.1", 1), ("cloud.example", 0)]


def test_reference_messages_ends_with_user_not_assistant_prefill():
    """Advisory reference views must never end on an assistant turn.

    Mid-tool-loop the conversation ends on an assistant/tool exchange. Anthropic
    (and OpenRouter→Anthropic) treat a trailing assistant turn as an assistant
    prefill to continue, and no-prefill models (e.g. Claude Opus 4.8) reject it
    with ``400 ... must end with a user message``. We append a synthetic user
    turn asking for judgement rather than DELETING the agent's latest context —
    the reference must still see the current state to advise on it.
    """
    from agent.moa_loop import _reference_messages

    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2 current"},
        {
            "role": "assistant",
            "content": "let me reason then call a tool",
            "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "the tool output"},
    ]

    view = _reference_messages(messages)

    assert view, "advisory view should not be empty"
    assert view[-1]["role"] == "user"
    joined = "\n".join(m["content"] for m in view)
    # The agent's latest action and its result are preserved, not dropped.
    assert "let me reason then call a tool" in joined
    assert "[called tool: f(" in joined
    assert "[tool result: the tool output]" in joined
    # Earlier context preserved too.
    assert "q1" in joined and "a1" in joined and "q2 current" in joined








def test_run_reference_prepends_advisory_system_prompt(monkeypatch):
    """Each reference call gets the advisory-role system prompt first.

    Without it the reference assumes it is the acting agent and refuses ("I
    can't access repositories/URLs from here") or tries to call tools it
    doesn't have. The system prompt reframes it as an analyst advising the
    aggregator, and the advisory transcript still ends on a user turn.
    """
    from agent.moa_loop import _REFERENCE_SYSTEM_PROMPT, _run_reference

    captured = {}

    def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return _response("advice")

    monkeypatch.setattr("agent.moa_loop.call_llm", fake_call_llm)

    _label, text, _acct = _run_reference(
        {"provider": "openai-codex", "model": "gpt-5.5"},
        [{"role": "user", "content": "review this PR"}],
    )

    assert text == "advice"
    msgs = captured["messages"]
    assert msgs[0] == {"role": "system", "content": _REFERENCE_SYSTEM_PROMPT}
    assert msgs[-1]["role"] == "user"








def test_references_run_in_parallel(monkeypatch):
    """References fan out concurrently (delegate-batch semantics), not serially.

    The two dispatched references rendezvous on a barrier: a serial fan-out
    could never release it, so the call would fail instead of returning
    ``resp-p1``. Order is preserved and a failing reference is isolated.
    """
    import threading

    from agent import moa_loop

    # Force _extract_text down its fallback path (no transport normalize).
    monkeypatch.setattr(moa_loop, "get_transport", lambda *_a, **_k: None)

    both_in_flight = threading.Barrier(2, timeout=10)

    def slow_call_llm(**kwargs):
        model = kwargs["model"]
        if model == "boom":
            raise RuntimeError("kaboom")
        both_in_flight.wait()
        return _response(f"resp-{kwargs['provider']}")

    monkeypatch.setattr(moa_loop, "call_llm", slow_call_llm)

    refs = [
        {"provider": "p1", "model": "ok"},
        {"provider": "moa", "model": "preset"},  # recursion guard, not dispatched
        {"provider": "p2", "model": "boom"},  # failure isolated
        {"provider": "p3", "model": "ok"},
    ]

    out = moa_loop._run_references_parallel(
        refs, [{"role": "user", "content": "hi"}], temperature=0.6, max_tokens=64
    )

    # Output order matches input order (stable Reference N labelling).
    assert [label for label, _, _ in out] == ["p1:ok", "moa:preset", "p2:boom", "p3:ok"]
    assert "recursively reference MoA" in out[1][1]
    assert out[2][1].startswith("[failed:")
    assert out[0][1] == "resp-p1"
    assert out[3][1] == "resp-p3"




def test_references_parallel_interrupt_aborts_wait(monkeypatch):
    """A user interrupt mid-fanout must stop the wait instead of blocking
    until every reference (including a wedged one) finishes or times out on
    its own — mirroring the interrupt check agent.tool_executor already
    applies to its own concurrent tool batch."""
    import threading
    import time

    from agent import moa_loop

    monkeypatch.setattr(moa_loop, "get_transport", lambda *_a, **_k: None)
    monkeypatch.setattr(moa_loop, "_REFERENCE_POLL_INTERVAL_S", 0.05)

    fake_agent = SimpleNamespace(_interrupt_requested=False)
    release_wedged = threading.Event()

    def fake_call_llm(**kwargs):
        if kwargs["provider"] == "fast":
            return _response("fast output")
        # "wedged" — never returns within the test unless released, standing
        # in for a reference whose own (possibly very long) timeout hasn't
        # elapsed yet.
        release_wedged.wait(timeout=5)
        return _response("should not be observed")

    monkeypatch.setattr(moa_loop, "call_llm", fake_call_llm)

    refs = [
        {"provider": "fast", "model": "m1"},
        {"provider": "wedged", "model": "m2"},
    ]
    try:
        start = time.monotonic()
        out = moa_loop._run_references_parallel(
            refs, [{"role": "user", "content": "hi"}], agent=fake_agent,
            # The interrupt arrives right after the fast reference is recorded,
            # while the wedged one is still in flight.
            progress_callback=lambda done, total, label: setattr(fake_agent, "_interrupt_requested", True),
        )
        elapsed = time.monotonic() - start

        # Must return promptly once interrupted, not block for the wedged
        # reference's full (5s test-simulated) duration.
        assert elapsed < 2.0, f"interrupt did not abort the wait (took {elapsed:.2f}s)"
        assert out[0][1] == "fast output"
        assert "interrupted" in out[1][1]
    finally:
        release_wedged.set()  # don't leak a blocked thread past the test










def test_slot_runtime_anthropic_oauth_routes_through_provider_branch(monkeypatch):
    """Native anthropic slots must keep their provider identity, not collapse to custom.

    anthropic OAuth setup-tokens (sk-ant-oat*) require Bearer auth + the
    ``anthropic-beta: oauth-*`` header, which only the anthropic provider branch
    of call_llm adds. _slot_runtime forwards the resolved base_url/api_key for
    every provider now; the single chokepoint that must NOT collapse anthropic
    to provider=custom (which would send the token as x-api-key → bare 429) is
    _resolve_task_provider_model via _preserve_provider_with_base_url.
    """
    from agent import moa_loop
    from agent.auxiliary_client import _resolve_task_provider_model

    def fake_resolve(*, requested, target_model=None):
        return {
            "provider": requested,
            "base_url": "https://resolved.example/v1",
            "api_key": "resolved-key",
        }

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider", fake_resolve
    )

    # _slot_runtime forwards the resolved endpoint for anthropic like any slot.
    anthropic_rt = moa_loop._slot_runtime(
        {"provider": "anthropic", "model": "claude-opus-4-8"}
    )
    assert anthropic_rt["provider"] == "anthropic"
    assert anthropic_rt["base_url"] == "https://resolved.example/v1"

    # The chokepoint preserves anthropic identity despite the explicit base_url,
    # so call_llm routes through the anthropic provider branch (not custom).
    resolved_provider, _model, _base_url, _api_key, _mode = _resolve_task_provider_model(
        task="moa_reference",
        provider="anthropic",
        model="claude-opus-4-8",
        base_url="https://resolved.example/v1",
        api_key="resolved-key",
    )
    assert resolved_provider == "anthropic"

    # A generic provider (openrouter) is likewise forwarded and preserved.
    other_rt = moa_loop._slot_runtime(
        {"provider": "openrouter", "model": "some-model"}
    )
    assert other_rt["provider"] == "openrouter"
    assert other_rt["model"] == "some-model"
    assert other_rt["base_url"] == "https://resolved.example/v1"
    assert other_rt["api_key"] == "resolved-key"


def _response_with_usage(content="advice", *, prompt=100, completion=50, cached=0):
    """A fake response carrying OpenAI-style usage so normalize_usage works."""
    details = SimpleNamespace(cached_tokens=cached, cache_write_tokens=0)
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=details,
        output_tokens_details=None,
    )
    message = SimpleNamespace(content=content, tool_calls=[])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=usage, model="fake-model")


def test_run_reference_captures_usage_and_cost(monkeypatch):
    """A reference call returns per-advisor CanonicalUsage + priced cost.

    Before this, _run_reference discarded response.usage entirely, so the
    advisor fan-out was invisible to cost tracking.
    """
    from agent.moa_loop import _RefAccounting, _run_reference
    from agent.usage_pricing import CanonicalUsage

    monkeypatch.setattr(
        "agent.moa_loop.call_llm",
        lambda **kw: _response_with_usage(prompt=1000, completion=200, cached=400),
    )
    # Keep runtime resolution + pricing deterministic.
    monkeypatch.setattr(
        "agent.moa_loop._slot_runtime",
        lambda slot: {"provider": "openrouter", "model": slot.get("model")},
    )
    monkeypatch.setattr(
        "agent.usage_pricing.estimate_usage_cost",
        lambda *a, **k: SimpleNamespace(amount_usd=0.0123, status="estimated", source="table"),
    )

    _label, text, acct = _run_reference(
        {"provider": "openrouter", "model": "vendor/adv-model"},
        [{"role": "user", "content": "state?"}],
    )

    assert text == "advice"
    assert isinstance(acct, _RefAccounting)
    assert isinstance(acct.usage, CanonicalUsage)
    # prompt_tokens=1000 with 400 cached → 600 fresh input + 400 cache_read.
    assert acct.usage.input_tokens == 600
    assert acct.usage.cache_read_tokens == 400
    assert acct.usage.output_tokens == 200
    assert acct.cost_usd == 0.0123




def test_canonical_usage_add():
    """CanonicalUsage sums per bucket (used to fold advisor tokens in)."""
    from agent.usage_pricing import CanonicalUsage

    a = CanonicalUsage(input_tokens=100, output_tokens=20, cache_read_tokens=5)
    b = CanonicalUsage(input_tokens=50, output_tokens=10, cache_write_tokens=3)
    total = a + b
    assert total.input_tokens == 150
    assert total.output_tokens == 30
    assert total.cache_read_tokens == 5
    assert total.cache_write_tokens == 3
    assert total.request_count == 2






def test_reference_guidance_appended_at_end_in_tool_loop():
    """In an agentic loop the reference block must land at the END of the prompt.

    The most recent user turn is the original task near the top of the context;
    merging the per-turn (volatile) reference block into it would diverge the
    prompt prefix early and defeat the server's KV-cache reuse, forcing a full
    re-prefill of the whole conversation on every tool-loop step.
    """
    from agent.moa_loop import _attach_reference_guidance

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "ORIGINAL TASK"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "tool result", "tool_call_id": "1"},
    ]
    _attach_reference_guidance(messages, "REFERENCE BLOCK")

    # The original (top-of-context) user turn is untouched, so the prefix stays
    # cache-reusable across steps.
    assert messages[1]["content"] == "ORIGINAL TASK"
    # The reference block is appended as a new trailing turn, not merged upstream.
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "REFERENCE BLOCK"
    assert len(messages) == 5




def test_reference_messages_flattens_cache_decorated_content():
    """Cache-decorated turns (content-part lists) must not blind the references.

    conversation_loop runs apply_anthropic_cache_control BEFORE the MoA facade
    when the preset's aggregator is a cache-honoring Claude route (post-#57675).
    That converts string content into [{"type": "text", "text": ...,
    "cache_control": ...}] lists. The advisory view previously read only string
    content, so the user's ENTIRE prompt flattened to "" — Claude references
    then 400'd ("messages: at least one message is required") while tolerant
    models answered "no user request is present" (live incident, Jul 14 2026,
    preset "closed", session 20260714_001520_28157b).
    """
    from agent.moa_loop import _reference_messages
    from agent.prompt_caching import apply_anthropic_cache_control

    plain = [
        {"role": "system", "content": "hermes system prompt"},
        {"role": "user", "content": "Can we get codex usage resets into hermes?"},
    ]
    decorated = apply_anthropic_cache_control(plain, native_anthropic=False)
    # Premise: decoration really converts the user turn to a content-part list.
    assert isinstance(decorated[1]["content"], list)

    view = _reference_messages(decorated)

    assert view == [
        {"role": "user", "content": "Can we get codex usage resets into hermes?"}
    ]
    # Invariant: decorated and undecorated transcripts produce the SAME
    # advisory view — so decoration can never change what references see,
    # and the advisory prefix stays byte-stable for advisor prompt caching.
    assert view == _reference_messages(plain)













def test_prepared_aggregator_preserves_reasoning_config(monkeypatch):
    """Prepared MoA requests retain the acting aggregator reasoning policy."""
    from agent import moa_loop

    captured = {}
    expected_reasoning = {"enabled": True, "effort": "high"}

    def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return _response("aggregator acted")

    monkeypatch.setattr(moa_loop, "call_llm", fake_call_llm)
    monkeypatch.setattr(moa_loop, "_aggregator_reasoning_config", lambda _slot: expected_reasoning)
    monkeypatch.setattr(
        moa_loop,
        "_slot_runtime",
        lambda slot: {"provider": slot["provider"], "model": slot["model"]},
    )

    facade = moa_loop.MoAChatCompletions("review")
    facade._call_prepared_aggregator(
        {
            "messages": [{"role": "user", "content": "question"}],
            "aggregator": {"provider": "openrouter", "model": "aggregator"},
            "aggregator_temperature": None,
        },
        {},
    )

    assert captured["reasoning_config"] == expected_reasoning







def test_interrupted_but_completed_reference_keeps_real_accounting(monkeypatch):
    """A reference that finishes between the interrupt check and the reap
    must keep its REAL output and accounting — the call billed."""
    from concurrent.futures import wait as real_wait

    from agent import moa_loop

    monkeypatch.setattr(moa_loop, "get_transport", lambda *_a, **_k: None)
    monkeypatch.setattr(moa_loop, "_REFERENCE_POLL_INTERVAL_S", 0.05)

    fake_agent = SimpleNamespace(_interrupt_requested=True)

    def fake_call_llm(**kwargs):
        return _response_with_usage("slowish output", prompt=11, completion=4)

    # Force the exact race: the wait loop reports the future as still
    # pending (so the interrupt path is taken) even though the underlying
    # call has already completed — the reap must then hit the done() branch
    # and keep the real result instead of writing a placeholder.
    def fake_wait(pending, timeout=None):
        real_wait(pending)  # let the call actually finish (it billed)
        return set(), set(pending)  # report it as still pending

    monkeypatch.setattr(moa_loop, "_futures_wait", fake_wait)
    monkeypatch.setattr(moa_loop, "call_llm", fake_call_llm)
    monkeypatch.setattr(
        moa_loop,
        "_slot_runtime",
        lambda slot: {"provider": slot["provider"], "model": slot["model"]},
    )

    out = moa_loop._run_references_parallel(
        [{"provider": "slowish", "model": "m1"}],
        [{"role": "user", "content": "hi"}],
        agent=fake_agent,
    )

    # The completed call's real output + usage must survive the reap.
    assert out[0][1] == "slowish output"
    acct = out[0][2]
    assert isinstance(acct, moa_loop._RefAccounting)
    assert acct.usage.input_tokens == 11


def test_late_completing_interrupted_reference_feeds_accounting_sink(monkeypatch):
    """A reference still in flight at interrupt time gets a placeholder in
    the results, but its eventual REAL accounting must reach the sink."""
    import threading
    import time

    from agent import moa_loop

    monkeypatch.setattr(moa_loop, "get_transport", lambda *_a, **_k: None)
    monkeypatch.setattr(moa_loop, "_REFERENCE_POLL_INTERVAL_S", 0.05)

    fake_agent = SimpleNamespace(_interrupt_requested=False)
    release = threading.Event()
    sink_calls = []
    sink_seen = threading.Event()

    def sink(label, accounting):
        sink_calls.append((label, accounting))
        sink_seen.set()

    def fake_call_llm(**kwargs):
        if kwargs["provider"] == "fast":
            return _response("fast output")
        # wedged: blocks past the interrupt, completes later.
        release.wait(timeout=5)
        return _response_with_usage("late output", prompt=21, completion=2)

    monkeypatch.setattr(moa_loop, "call_llm", fake_call_llm)
    monkeypatch.setattr(
        moa_loop,
        "_slot_runtime",
        lambda slot: {"provider": slot["provider"], "model": slot["model"]},
    )

    out = moa_loop._run_references_parallel(
        [
            {"provider": "fast", "model": "m1"},
            {"provider": "wedged", "model": "m2"},
        ],
        [{"role": "user", "content": "hi"}],
        agent=fake_agent,
        # Raise the interrupt once the fast slot is RECORDED (progress fires after collect), so
        # only the wedged slot is in flight at settle time. Raising it inside the fast call
        # raced the fast future's own completion: a descheduled worker left fast pending too,
        # and its late accounting could reach the sink first (CI run 35857532727).
        progress_callback=lambda done, total, label: setattr(fake_agent, "_interrupt_requested", True),
        late_accounting_sink=sink,
    )

    # The fast slot was collected for real; the wedged slot returned a placeholder with zeroed accounting…
    assert out[0][1] == "fast output"
    assert out[1][1] == moa_loop._INTERRUPTED_REFERENCE_NOTE
    assert out[1][2].usage.input_tokens == 0

    # …then completes late; its real billed usage must reach the sink.
    release.set()
    # Under load the poll loop can see the interrupt before it collects the fast slot too, so fast may
    # also arrive late and first; the contract is about the wedged slot's row, not sink ordering.
    deadline = time.monotonic() + 5
    while not any("wedged" in label for label, _ in sink_calls) and time.monotonic() < deadline:
        sink_seen.wait(timeout=0.2)
    wedged = [acct for label, acct in sink_calls if "wedged" in label]
    assert wedged, f"late accounting for the wedged slot never reached the sink: {[l for l, _ in sink_calls]}"
    assert wedged[0].usage.input_tokens == 21


def test_facade_does_not_cache_interrupted_reference_results(monkeypatch, tmp_path):
    """An interrupted fan-out is a partial snapshot — caching it would replay
    placeholder notes on every later iteration of the turn. The facade must
    leave the cache empty so the next create() re-runs the references, and
    a late-completing reference's real spend must land in pending usage."""
    from agent import moa_loop
    from agent.usage_pricing import CanonicalUsage

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
moa:
  default_preset: review
  presets:
    review:
      reference_models:
        - provider: openrouter
          model: advisor
      aggregator:
        provider: openrouter
        model: aggregator
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))

    interrupted_outputs = [
        (
            "openrouter:advisor",
            moa_loop._INTERRUPTED_REFERENCE_NOTE,
            moa_loop._RefAccounting(CanonicalUsage()),
        )
    ]

    def fake_fanout(*args, **kwargs):
        return list(interrupted_outputs)

    monkeypatch.setattr(moa_loop, "_run_references_parallel", fake_fanout)
    monkeypatch.setattr(moa_loop, "call_llm", lambda **k: _response("acted"))
    monkeypatch.setattr(
        moa_loop,
        "_slot_runtime",
        lambda slot: {"provider": slot["provider"], "model": slot["model"]},
    )

    facade = moa_loop.MoAChatCompletions("review")
    facade.create(messages=[{"role": "user", "content": "go"}], tools=[])

    # Interrupted results must not be cached as this state's advice.
    assert facade._ref_cache_key is None
    assert facade._ref_cache_outputs == []

    # A late completion depositing real spend is picked up by consume().
    facade._record_late_reference_accounting(
        "openrouter:advisor",
        moa_loop._RefAccounting(CanonicalUsage(input_tokens=33), 0.42),
    )
    usage, cost = facade.consume_reference_usage()
    assert usage.input_tokens == 33
    assert cost == pytest.approx(0.42)
    # And consume() drained it — no double count.
    usage2, cost2 = facade.consume_reference_usage()
    assert usage2.input_tokens == 0
    assert cost2 is None


class _RecordingSessionDB:
    """Captures the usage deltas the agent queues (``queue_token_counts`` keywords)."""

    def __init__(self):
        self.deltas = []

    def queue_token_counts(self, session_id, **kwargs):
        self.deltas.append((session_id, kwargs))

    def flush_token_counts(self):
        pass


def _moa_settle_agent(session_id):
    agent = SimpleNamespace(
        session_id=session_id, provider="moa", model="review", base_url="moa://local", platform="cli",
        _session_db=_RecordingSessionDB(), _session_db_created=True, session_api_calls=0,
        session_estimated_cost_usd=0.0, **{f"session_{k}_tokens": 0 for k in (
            "prompt", "completion", "total", "input", "output", "cache_read", "cache_write", "reasoning")},
    )
    return agent


def _moa_review_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "moa:\n  default_preset: review\n  presets:\n    review:\n      reference_models:\n"
        "        - provider: openrouter\n          model: advisor\n      aggregator:\n"
        "        provider: openrouter\n        model: aggregator\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))


def test_advisor_spend_without_acting_usage_settles_on_its_own_session_once(tmp_path, monkeypatch):
    """The aggregator fails after the fan-out ran: the turn exit charges the advisors' spend to
    the session the fan-out ran for, without counting an acting call, and only once."""
    from agent import moa_loop
    from agent.turn_usage import settle_moa_reference_spend
    from agent.usage_pricing import CanonicalUsage

    _moa_review_home(tmp_path, monkeypatch)
    spent = [("openrouter:advisor", "advice", moa_loop._RefAccounting(CanonicalUsage(input_tokens=1000, output_tokens=200), 0.25))]
    monkeypatch.setattr(moa_loop, "_run_references_parallel", lambda *a, **k: list(spent))
    monkeypatch.setattr(moa_loop, "_slot_runtime", lambda slot: {"provider": slot["provider"], "model": slot["model"]})

    def failing_aggregator(**_kwargs):
        raise RuntimeError("aggregator down")

    monkeypatch.setattr(moa_loop, "call_llm", failing_aggregator)
    agent = _moa_settle_agent("sess-A")
    from agent.where_ran import begin_dispatch, note_failed_attempt
    agent.client = moa_loop.MoAClient("review", agent=agent)
    agent._turn_route_task = "voice_chat"
    begin_dispatch(agent)
    with pytest.raises(RuntimeError):
        agent.client.chat.completions.create(messages=[{"role": "user", "content": "go"}], tools=[])
    note_failed_attempt(agent)
    agent.client, agent.provider = object(), "custom"  # outer fallback replaces the acting client
    agent._turn_route_task = ""  # the voice route was restored before settlement
    settle_moa_reference_spend(agent)
    settle_moa_reference_spend(agent)  # idempotent: nothing left to charge

    assert (agent.session_input_tokens, agent.session_output_tokens) == (1000, 200)
    assert agent.session_estimated_cost_usd == pytest.approx(0.25)
    assert agent.session_api_calls == 0
    [(session_id, delta)] = agent._session_db.deltas
    assert session_id == "sess-A"
    assert (delta["input_tokens"], delta["output_tokens"], delta["api_call_count"]) == (1000, 200, 0)
    assert delta["estimated_cost_usd"] == pytest.approx(0.25)
    assert (delta["task"], delta["billing_provider"]) == ("voice_chat", "moa")


def test_late_advisor_deposit_after_a_session_change_stays_with_its_fanout_session(tmp_path, monkeypatch):
    """An interrupted advisor that finishes billing after the session changed (``/new``) is
    charged to the session it ran for in state.db, never to the new session's turn."""
    from agent import moa_loop
    from agent.turn_usage import settle_moa_reference_spend
    from agent.usage_pricing import CanonicalUsage

    _moa_review_home(tmp_path, monkeypatch)
    sinks = []

    def interrupted_fanout(*_args, late_accounting_sink=None, **_kwargs):
        sinks.append(late_accounting_sink)
        return [("openrouter:advisor", moa_loop._INTERRUPTED_REFERENCE_NOTE, moa_loop._RefAccounting(CanonicalUsage()))]

    monkeypatch.setattr(moa_loop, "_run_references_parallel", interrupted_fanout)
    monkeypatch.setattr(moa_loop, "call_llm", lambda **k: _response("acted"))
    monkeypatch.setattr(moa_loop, "_slot_runtime", lambda slot: {"provider": slot["provider"], "model": slot["model"]})
    agent = _moa_settle_agent("sess-A")
    agent.client = moa_loop.MoAClient("review", agent=agent)
    agent.client.chat.completions.create(messages=[{"role": "user", "content": "go"}], tools=[])
    settle_moa_reference_spend(agent)

    agent.session_id = "sess-B"  # the session changed before the abandoned advisor finished
    sinks[0]("openrouter:advisor", moa_loop._RefAccounting(CanonicalUsage(input_tokens=33), 0.42))
    usage, cost = agent.client.consume_reference_usage()  # sess-B's acting response
    assert (usage.input_tokens, cost) == (0, None)

    settle_moa_reference_spend(agent)
    assert agent.session_input_tokens == 0 and agent.session_estimated_cost_usd == 0.0
    [(session_id, delta)] = agent._session_db.deltas
    assert session_id == "sess-A"
    assert (delta["input_tokens"], delta["api_call_count"]) == (33, 0)
    assert delta["estimated_cost_usd"] == pytest.approx(0.42)



def _late_advisor_turn(tmp_path, monkeypatch, db):
    """One interrupted MoA turn on a real store: the advisor is still billing when the turn exits.
    Returns ``(agent, release, acting_calls)``; ``release()`` lets the abandoned advisor finish."""
    import threading

    from agent import moa_loop
    from agent.turn_usage import settle_moa_reference_spend
    from agent.usage_pricing import CanonicalUsage
    from tests.fixtures.storage_seed import seed_session

    _moa_review_home(tmp_path, monkeypatch)
    for session_id in ("sess-A", "sess-B"):
        seed_session(db, session_id, "cli")
    gate, started = threading.Event(), threading.Event()

    def wedged_advisor(slot, _messages, **_kwargs):
        started.set()
        agent._interrupt_requested = True  # the user interrupts while this advisor is in flight
        gate.wait(10)
        return "openrouter:advisor", "late advice", moa_loop._RefAccounting(CanonicalUsage(input_tokens=33, output_tokens=7), 0.42)

    acting_calls = []
    monkeypatch.setattr(moa_loop, "_REFERENCE_POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(moa_loop, "_run_reference", wedged_advisor)
    monkeypatch.setattr(moa_loop, "call_llm", lambda **k: acting_calls.append(k) or _response("acted"))
    monkeypatch.setattr(moa_loop, "_slot_runtime", lambda slot: {"provider": slot["provider"], "model": slot["model"]})
    agent = _moa_settle_agent("sess-A")
    agent._session_db = agent.persistence = db
    agent._interrupt_requested = False
    agent.client = moa_loop.MoAClient("review", agent=agent)
    agent.client.chat.completions.create(messages=[{"role": "user", "content": "go"}], tools=[])
    assert started.is_set()
    settle_moa_reference_spend(agent)  # the turn exits; nothing has billed yet
    return agent, gate.set, acting_calls


def _wait_for(predicate):
    import time

    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    return predicate()


@pytest.mark.parametrize("new_session", [False, True], ids=["same-session", "after-new"])
def test_advisor_finishing_after_turn_exit_is_charged_once_with_no_later_turn(tmp_path, monkeypatch, new_session):
    """An interrupted advisor that finishes billing after its turn exited, with no later turn on
    the agent, is charged when it lands: to the session it ran for, once, with no acting call;
    after ``/new`` the new session is never charged."""
    from agent.turn_usage import settle_moa_reference_spend
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=tmp_path / "store"), eager=True)
    try:
        agent, release, acting_calls = _late_advisor_turn(tmp_path, monkeypatch, db)
        calls_at_exit = len(acting_calls)
        assert db.sessions.get("sess-A").input_tokens == 0
        if new_session:
            agent.session_id = "sess-B"
        release()
        assert _wait_for(lambda: db.sessions.get("sess-A").input_tokens == 33)
        settle_moa_reference_spend(agent)  # a later exit finds nothing left to charge
        row, other = db.sessions.get("sess-A"), db.sessions.get("sess-B")
        assert (row.input_tokens, row.output_tokens, row.api_call_count) == (33, 7, 0)
        assert row.estimated_cost_usd == pytest.approx(0.42)
        assert (other.input_tokens, other.estimated_cost_usd or 0) == (0, 0)
        assert agent.session_input_tokens == (0 if new_session else 33)
        assert agent.session_estimated_cost_usd == pytest.approx(0.0 if new_session else 0.42)
        assert agent.client.consume_reference_usage("sess-A")[1] is None
        assert len(acting_calls) == calls_at_exit
    finally:
        db.close()


def test_advisor_finishing_after_agent_close_is_never_written(tmp_path, monkeypatch):
    """Agent close settles what is pending and stops late charging without waiting for the
    advisor: one finishing afterwards is not written to the store the close released."""
    import time

    from agent.turn_usage import settle_moa_reference_spend
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=tmp_path / "store"), eager=True)
    try:
        import threading

        from agent import turn_usage

        dropped = threading.Event()
        monkeypatch.setattr(turn_usage, "_drop_late_reference_spend", lambda pending: dropped.set())
        agent, release, _ = _late_advisor_turn(tmp_path, monkeypatch, db)
        started = time.monotonic()
        settle_moa_reference_spend(agent, closing=True)
        assert time.monotonic() - started < 1.0  # close never waits on an in-flight advisor
        release()
        assert dropped.wait(5)
        assert (db.sessions.get("sess-A").input_tokens, agent.session_input_tokens) == (0, 0)
    finally:
        db.close()


class _CountingCtxLen:
    """Stub for get_model_context_length that counts resolutions."""

    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def _trim(messages, *, window=1000, reserve=None, cache=None, counting=None,
          monkeypatch=None):
    from agent import model_metadata, moa_loop

    stub = counting or _CountingCtxLen(window)
    monkeypatch.setattr(model_metadata, "get_model_context_length", stub)
    return moa_loop._trim_messages_for_reference(
        messages,
        {"provider": "openrouter", "model": "small-window"},
        {"provider": "openrouter", "model": "small-window"},
        reserve_output_tokens=reserve,
        context_length_cache=cache,
    )


def _advisory_view(n_pairs, chunk="x" * 400):
    """A text-only advisory view: system + n user/assistant pairs + trailing user."""
    msgs = [{"role": "system", "content": "advisory system prompt"}]
    for i in range(n_pairs):
        msgs.append({"role": "user", "content": f"u{i} {chunk}"})
        msgs.append({"role": "assistant", "content": f"a{i} {chunk}"})
    msgs.append({"role": "user", "content": "judge the state above"})
    return msgs












def test_reference_trim_context_length_cache_hits_once(monkeypatch):
    """A shared per-turn cache resolves each (provider, model) window once."""
    cache = {}
    stub = _CountingCtxLen(10_000_000)
    msgs = _advisory_view(2)
    for _ in range(4):
        _trim(list(msgs), cache=cache, counting=stub, monkeypatch=monkeypatch)
    assert stub.calls == 1
    assert cache == {("openrouter", "small-window"): 10_000_000}


def test_reference_trim_caches_resolution_failures(monkeypatch):
    """A failing metadata source is probed once, not per reference call."""
    cache = {}
    stub = _CountingCtxLen(RuntimeError("metadata down"))
    msgs = _advisory_view(2)
    for _ in range(3):
        out = _trim(list(msgs), cache=cache, counting=stub, monkeypatch=monkeypatch)
        assert out == msgs
    assert stub.calls == 1
    assert cache == {("openrouter", "small-window"): None}


def _naive_reference_trim(messages, budget):
    """The original pop-and-re-estimate loop, kept as the spec for equivalence."""
    from agent.model_metadata import estimate_messages_tokens_rough

    has_system = bool(messages) and messages[0].get("role") == "system"
    head = [messages[0]] if has_system else []
    body = list(messages[1:] if has_system else messages)
    while len(body) > 2 and estimate_messages_tokens_rough(head + body) > budget:
        body.pop(0)
        while len(body) > 2 and body[0].get("role") == "assistant":
            body.pop(0)
    while len(body) > 1 and body[0].get("role") == "assistant":
        body.pop(0)
    return head + body


def test_reference_trim_matches_naive_pop_loop(monkeypatch):
    """Running-total trim returns the same frames as the naive loop."""
    import random

    from agent import moa_loop

    rng = random.Random(20260802)
    for _ in range(60):
        pairs = rng.randint(1, 30)
        msgs = []
        if rng.random() < 0.8:
            msgs.append({"role": "system", "content": "advisory " + "s" * rng.randint(0, 200)})
        for _i in range(pairs):
            msgs.append({"role": "user", "content": "u" * rng.randint(0, 800)})
            msgs.append({"role": "assistant", "content": "a" * rng.randint(0, 800)})
            # Occasional assistant runs to exercise the user-first sweep.
            if rng.random() < 0.2:
                msgs.append({"role": "assistant", "content": "extra"})
        msgs.append({"role": "user", "content": "judge the state above"})

        window = rng.choice([800, 1500, 3000, 6000])
        reserve = rng.choice([0, 50, 500])
        reserve_eff = reserve if reserve > 0 else moa_loop._REFERENCE_DEFAULT_OUTPUT_RESERVE
        budget = int(window * (1.0 - moa_loop._REFERENCE_TRIM_SAFETY_FRACTION)) - reserve_eff

        # The real function returns the messages untouched when the budget
        # is not positive; the naive loop has no such early exit.
        expected = (
            _naive_reference_trim(list(msgs), budget)
            if budget > 0
            else list(msgs)
        )
        got = _trim(
            list(msgs),
            window=window,
            reserve=reserve if reserve > 0 else None,
            monkeypatch=monkeypatch,
        )
        assert got == expected


def test_reference_trim_weighs_each_message_once(monkeypatch):
    """Heavy trims stay O(n): no full re-estimate per dropped frame."""
    from agent import model_metadata

    weighed = {"n": 0}
    real = model_metadata.estimate_messages_tokens_rough

    def counting(msgs):
        weighed["n"] += len(msgs)
        return real(msgs)

    monkeypatch.setattr(
        model_metadata, "estimate_messages_tokens_rough", counting
    )
    msgs = _advisory_view(100)
    out = _trim(list(msgs), window=3000, reserve=50, monkeypatch=monkeypatch)
    assert len(out) < len(msgs)
    # One full-list estimate plus one single-message weigh per frame: 2n.
    # The naive loop would weigh ~n^2/2 for a trim this deep.
    assert weighed["n"] <= 2 * len(msgs)



def test_render_tool_calls_tolerates_namespace_shapes():
    """SDK-shaped (SimpleNamespace) tool_call entries must render their real
    function name+args, not degrade to '[called tool: tool]'."""
    from agent.moa_loop import _render_tool_calls

    ns_call = SimpleNamespace(
        function=SimpleNamespace(name="web_search", arguments='{"query": "x"}')
    )
    dict_call = {"function": {"name": "read_file", "arguments": '{"path": "y"}'}}
    mixed = _render_tool_calls([ns_call, dict_call])

    assert '[called tool: web_search({"query": "x"})]' in mixed
    assert '[called tool: read_file({"path": "y"})]' in mixed

    # Dict entry with a namespace-shaped nested function also renders.
    hybrid = {"function": SimpleNamespace(name="terminal", arguments=None)}
    assert _render_tool_calls([hybrid]) == "[called tool: terminal]"

    # Degenerate shapes still fall back safely.
    assert _render_tool_calls([SimpleNamespace()]) == "[called tool: tool]"
