"""Review forks must reuse a same-route voice turn's effort (#156822)."""

import pytest

from agent.background_review import build_cache_parity_fork, release_cache_parity_fork
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, write_hermes_home

# Voice turns inherit the session's effort unless one is set: these tests set it explicitly.
_VOICE_OFF = "auxiliary:\n  voice_chat:\n    reasoning_effort: none\n"


@pytest.mark.parametrize("separate_voice_model", [False, True])
def test_review_reasoning_tracks_voice_without_changing_session(tmp_path, monkeypatch, separate_voice_model):
    with FakeLLMServer(default_text="done") as server:
        extra = "auxiliary:\n  voice_chat:\n    reasoning_effort: none\n"
        if separate_voice_model:
            extra += ("    provider: custom\n    model: voice-model\n"
                      f"    base_url: {server.base_url}\n    api_key: sk-test-voice\n")
        home = write_hermes_home(tmp_path / "home", server.base_url, extra_config=extra)
        monkeypatch.setenv("HERMES_HOME", str(home))
        parent = AIAgent(model="fake-model", provider="custom", base_url=server.base_url,
                         api_key="sk-test-main", quiet_mode=True, skip_context_files=True,
                         skip_memory=True, enabled_toolsets=["memory"],
                         reasoning_config={"enabled": True, "effort": "high"})
        parent._voice_turn_pending = True
        voice = parent.run_conversation("spoken question")
        voice_request = server.main_requests()[-1]
        assert voice_request["reasoning_effort"] == "none"
        assert parent.reasoning_config == {"enabled": True, "effort": "high"}

        fork, _, routed = build_cache_parity_fork(parent, max_iterations=2)
        try:
            assert not routed
            fork.run_conversation("review the turn", conversation_history=voice["messages"])
            expected = "high" if separate_voice_model else "none"
            assert server.main_requests()[-1]["reasoning_effort"] == expected
        finally:
            release_cache_parity_fork(parent, fork, task="background_review")

        typed = parent.run_conversation("typed question", conversation_history=voice["messages"])
        assert server.main_requests()[-1]["reasoning_effort"] == "high"
        fork, _, _ = build_cache_parity_fork(parent, max_iterations=2)
        try:
            fork.run_conversation("review typed turn", conversation_history=typed["messages"])
            assert server.main_requests()[-1]["reasoning_effort"] == "high"
        finally:
            release_cache_parity_fork(parent, fork, task="background_review")
            parent.release_clients()


@pytest.mark.parametrize("changed", [None, "model", "provider", "base_url", "api_mode"])
def test_anthropic_review_parity_is_bound_to_the_voice_runtime(changed):
    from types import SimpleNamespace

    from agent.anthropic_adapter import build_anthropic_kwargs
    from agent.background_review import _same_model_parity_kwargs
    from agent.voice_turn_route import end_voice_turn_route, review_reasoning

    parent = SimpleNamespace(
        provider="anthropic", model="claude-sonnet-5-5", base_url="https://api.anthropic.com",
        api_mode="anthropic_messages", reasoning_config={"enabled": False},
        _voice_route_state={"reasoning_config": {"enabled": True, "effort": "high"}},
        _turn_received_provider_response=True,
    )
    voice = build_anthropic_kwargs(parent.model, [{"role": "user", "content": "voice"}], None,
                                   4096, parent.reasoning_config)
    end_voice_turn_route(parent)
    if changed:
        setattr(parent, changed, getattr(parent, changed) + "-different")
    config = _same_model_parity_kwargs(parent, review_reasoning(parent))["reasoning_config"]
    review = build_anthropic_kwargs("claude-sonnet-5-5", [{"role": "user", "content": "review"}],
                                    None, 4096, config)
    if changed:
        assert review["thinking"]["type"] == "adaptive"
        assert review["output_config"] == {"effort": "high"}
    else:
        assert review["thinking"] == voice["thinking"] == {"type": "between_tools"}
        assert "output_config" not in review
    assert parent.reasoning_config == {"enabled": True, "effort": "high"}


@pytest.mark.parametrize("deferred", [False, True])
def test_scheduled_review_keeps_effort_after_next_turn(tmp_path, monkeypatch, deferred):
    import run_agent
    from agent import background_review as bg
    from agent import review_idle_queue as idle
    from agent.background_review import _same_model_parity_kwargs
    from agent.voice_turn_route import review_reasoning

    with FakeLLMServer(default_text="done") as server:
        home = write_hermes_home(tmp_path / "home", server.base_url, extra_config=_VOICE_OFF)
        monkeypatch.setenv("HERMES_HOME", str(home))
        parent = AIAgent(model="fake-model", provider="custom", base_url=server.base_url,
                         api_key="sk-test-main", quiet_mode=True, skip_context_files=True,
                         skip_memory=True, enabled_toolsets=["memory"],
                         reasoning_config={"enabled": True, "effort": "high"})
        parent._voice_turn_pending = True
        voice = parent.run_conversation("voice")
        targets, observed = [], []
        queue = idle.ReviewIdleQueue()
        monkeypatch.setattr(queue, "_ensure_thread", lambda: None)
        monkeypatch.setattr(idle, "QUEUE", queue)
        monkeypatch.setattr(run_agent, "_review_should_defer", lambda *_: deferred)
        monkeypatch.setattr(bg, "load_background_review_settings", lambda: (True, {}))

        class HeldThread:
            def __init__(self, *, target, **kwargs):
                targets.append(target)

            def start(self):
                pass

        with monkeypatch.context() as scheduling:
            scheduling.setattr(run_agent.threading, "Thread", HeldThread)
            parent._spawn_background_review(voice["messages"], review_memory=True)
        # The next real entry clears the parent's marker before the held worker runs.
        parent.run_conversation("typed", conversation_history=voice["messages"])
        assert parent._voice_review_reasoning is None

        def record(agent, *args, review_run=None, **kwargs):
            observed.append(_same_model_parity_kwargs(agent, review_reasoning(agent))["reasoning_config"])
            bg.finish_background_review_run(agent, review_run)

        monkeypatch.setattr(bg, "_run_review_in_thread", record)
        if deferred:
            item = next(iter(queue._pending.values()))
            with monkeypatch.context() as scheduling:
                scheduling.setattr(run_agent.threading, "Thread", HeldThread)
                item.context.run(queue._dispatch, item)
        assert len(targets) == 1
        targets[0]()
        assert observed == [{"enabled": False}]
        assert parent.reasoning_config == {"enabled": True, "effort": "high"}
        parent.release_clients()


def _voice_parent(server, tmp_path, monkeypatch):
    home = write_hermes_home(tmp_path / "home", server.base_url, extra_config=_VOICE_OFF)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return AIAgent(model="fake-model", provider="custom", base_url=server.base_url, api_key="sk-test-main",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                   reasoning_config={"enabled": True, "effort": "high"})


@pytest.mark.parametrize("rejection, accepted", [
    ("Reasoning is mandatory for this endpoint and cannot be disabled.", "low"),  # stepped up to the floor
    ("Unrecognized request argument supplied: reasoning_effort", None),  # field omitted
])
def test_review_resends_what_the_voice_route_accepted(tmp_path, monkeypatch, rejection, accepted):
    with FakeLLMServer(default_text="done") as server:
        parent = _voice_parent(server, tmp_path, monkeypatch)
        server.push(Error(status=400, message=rejection))
        parent._voice_turn_pending = True
        voice = parent.run_conversation("spoken question")
        assert [r.get("reasoning_effort") for r in server.main_requests()] == ["none", accepted]

        fork, _, _ = build_cache_parity_fork(parent, max_iterations=2)
        try:
            fork.run_conversation("review the turn", conversation_history=voice["messages"])
        finally:
            release_cache_parity_fork(parent, fork, task="background_review")
            parent.release_clients()
        review = server.main_requests()[2:]
        assert [("reasoning_effort" in r, r.get("reasoning_effort")) for r in review] == [
            (accepted is not None, accepted)]


@pytest.mark.parametrize("turn", ["fallback", "no_response"])
def test_unmatched_voice_turn_leaves_review_on_session_effort(turn):
    from types import SimpleNamespace

    from agent.voice_turn_route import end_voice_turn_route, review_reasoning

    parent = SimpleNamespace(
        provider="custom", model="fallback-model", base_url="http://fallback.invalid/v1",
        api_mode="chat_completions", reasoning_config={"enabled": False},
        _voice_route_state={"reasoning_config": {"enabled": True, "effort": "high"}},
        _turn_received_provider_response=turn != "no_response", _fallback_activated=turn == "fallback",
    )
    end_voice_turn_route(parent)
    assert review_reasoning(parent) is None
    assert parent.reasoning_config == {"enabled": True, "effort": "high"}


def test_deferred_typed_review_ignores_a_later_voice_turn(tmp_path, monkeypatch):
    import run_agent
    from agent import background_review as bg
    from agent import review_idle_queue as idle
    from agent.voice_turn_route import review_reasoning

    with FakeLLMServer(default_text="done") as server:
        parent = _voice_parent(server, tmp_path, monkeypatch)
        typed = parent.run_conversation("typed")
        queue = idle.ReviewIdleQueue()
        monkeypatch.setattr(queue, "_ensure_thread", lambda: None)
        monkeypatch.setattr(idle, "QUEUE", queue)
        monkeypatch.setattr(run_agent, "_review_should_defer", lambda *_: True)
        monkeypatch.setattr(bg, "load_background_review_settings", lambda: (True, {}))
        parent._spawn_background_review(typed["messages"], review_memory=True)
        parent._voice_turn_pending = True
        parent.run_conversation("voice", conversation_history=typed["messages"])
        assert review_reasoning(parent) is not None  # the voice turn's own capture

        observed = []

        def record(agent, *args, review_run=None, **kwargs):
            observed.append(review_reasoning(agent))
            bg.finish_background_review_run(agent, review_run)

        class HeldThread:
            def __init__(self, *, target, **kwargs):
                self.start = target

        monkeypatch.setattr(bg, "_run_review_in_thread", record)
        item = next(iter(queue._pending.values()))
        with monkeypatch.context() as scheduling:
            scheduling.setattr(run_agent.threading, "Thread", HeldThread)
            item.context.run(queue._dispatch, item)
        assert observed == [None]
        parent.release_clients()


def test_routed_review_keeps_its_own_effort_after_a_voice_turn(tmp_path, monkeypatch):
    with FakeLLMServer(default_text="done") as server:
        parent = _voice_parent(server, tmp_path, monkeypatch)
        review_route = {"provider": "custom", "model": "review-model", "base_url": server.base_url,
                        "api_key": "sk-test-review", "reasoning_effort": "medium"}
        efforts = []
        for voice_turn in (False, True):
            parent._voice_turn_pending = voice_turn
            turn = parent.run_conversation("question")
            fork, _, routed = build_cache_parity_fork(parent, review_route, max_iterations=2)
            try:
                assert routed
                fork.run_conversation("review the turn", conversation_history=turn["messages"])
            finally:
                release_cache_parity_fork(parent, fork, task="background_review")
            efforts.append(server.main_requests()[-1].get("reasoning_effort"))
        parent.release_clients()
        assert efforts == ["medium", "medium"]


@pytest.mark.parametrize("ending, review_effort", [
    ("one_shot", "none"),  # thinking-only truncation: the recovery request went out with reasoning off
    ("failed_retry", "high"),  # that recovery request failed: the last accepted request was "high"
])
@pytest.mark.parametrize("inherit", [False, True])  # True: voice effort "" (inherit), no voice route
def test_review_resends_the_turns_last_accepted_reasoning(tmp_path, monkeypatch, inherit, ending, review_effort):
    script = [Text("", reasoning="thinking", finish_reason="length")]
    script += [Text("done")] if ending == "one_shot" else [Error(status=400, message="invalid request")]
    session = {"enabled": True, "effort": "high"} if inherit else {"enabled": False}
    with FakeLLMServer(script) as server:
        home = write_hermes_home(tmp_path / "home", server.base_url, extra_config=(
            "auxiliary:\n  voice_chat:\n    reasoning_effort: " + ('""' if inherit else "high") + "\n"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        parent = AIAgent(model="fake-model", provider="custom", base_url=server.base_url, api_key="sk-test-main",
                         quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"],
                         reasoning_config=dict(session))
        parent._voice_turn_pending = True
        voice = parent.run_conversation("voice")
        sent = len(server.main_requests())
        assert [r.get("reasoning_effort") for r in server.main_requests()[:2]] == ["high", "none"]

        fork, _, _ = build_cache_parity_fork(parent, max_iterations=2)
        try:
            fork.run_conversation("review the turn", conversation_history=voice["messages"])
        finally:
            release_cache_parity_fork(parent, fork, task="background_review")
            parent.release_clients()
        assert [r.get("reasoning_effort") for r in server.main_requests()[sent:]] == [review_effort]
        assert parent.reasoning_config == session


def test_default_voice_turn_keeps_an_effort_set_while_it_runs(monkeypatch):
    from types import SimpleNamespace

    from agent import auxiliary_task_config
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route, session_runtime_view

    monkeypatch.setattr(auxiliary_task_config, "_get_auxiliary_task_config", lambda task: {})
    parent = SimpleNamespace(
        provider="custom", model="fake-model", base_url="http://main.invalid/v1", api_mode="chat_completions",
        reasoning_config={"enabled": True, "effort": "high"}, _voice_turn_pending=True,
    )
    before = dict(vars(parent), _voice_turn_pending=False)
    assert begin_voice_turn_route(parent, [], "prompt") == "prompt"
    assert session_runtime_view(parent) is parent  # no route to hide: surfaces read the live agent
    parent.reasoning_config = {"enabled": True, "effort": "low"}  # the user picks an effort mid-turn
    parent._turn_received_provider_response = True
    end_voice_turn_route(parent)
    end_voice_turn_route(parent)  # every turn exit calls it
    assert parent.reasoning_config == {"enabled": True, "effort": "low"}
    assert parent._voice_review_reasoning["reasoning_config"] == {"enabled": True, "effort": "low"}
    after = vars(parent)
    assert {k: after[k] for k in before if k != "reasoning_config"} == {
        k: v for k, v in before.items() if k != "reasoning_config"}
