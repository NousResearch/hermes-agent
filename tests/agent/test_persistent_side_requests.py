"""Requests that are not the chat's own turn never run Persistent: a delegated subagent, the background
review fork, a ``/btw`` side question, a plugin's fork, a fallback provider, the iteration-limit summary.
They go out at the chat's ordinary effort."""
import pytest

from agent import chat_completion_helpers as cch
from agent import codex_persistent_turn as cpt
from agent import codex_service_tiers as tiers
from agent.chat_completion_helpers import _build_api_kwargs_for_mode
from agent.codex_runtime import _codex_turn_effort

CODEX_URL = "https://chatgpt.com/backend-api/codex"
ROUTE = {"provider": "openai-codex", "base_url": CODEX_URL, "api_key": "fake", "api_mode": "codex_responses",
         "model": "gpt-6.3-astra"}
PERSISTENT = {"enabled": True, "effort": "persistent"}
BUDGET = {"instructions": "Work until done.", "deadline_template": "Deadline: {{ deadline }}.",
          "budget_seconds": 86400, "refresh_interval_seconds": 43200}
CATALOG = {"slug": "gpt-6.3-astra", "supported_reasoning_levels": [{"effort": "max"}, {"effort": "persistent"}],
           "model_messages": {"persistent_instructions": "Catalog persistent text.", "persistent_turn_budget": BUDGET}}
MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]


def _profile(monkeypatch, effort):
    from hermes_cli import config
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": effort}})


@pytest.fixture
def parent(monkeypatch):
    from run_agent import AIAgent
    monkeypatch.setattr(tiers, "persistent_messages_for_model",
                        lambda token, base, model: tiers._advertised_persistent_messages(CATALOG))
    _profile(monkeypatch, "high")
    agent = AIAgent(**ROUTE, session_id="parent", quiet_mode=True, platform="cli", skip_memory=True,
                    reasoning_config=dict(PERSISTENT))
    yield agent
    agent.close()


def request(agent, messages=MESSAGES):
    return _build_api_kwargs_for_mode(agent, [dict(m) for m in messages])


def persistent_items(kwargs):
    return [i["content"][0]["text"] for i in kwargs["input"]
            if i.get("role") == "developer" and cpt._generated_text(i["content"][0]["text"])]


def child_of(parent):
    from agent.subagents.spawn import _build_child_agent
    return _build_child_agent(task_index=0, goal="g", context="c", toolsets=None, model=None, max_iterations=5,
                              task_count=1, parent_agent=parent)


def test_the_chats_own_turn_stays_persistent(parent):
    own = request(parent)
    assert own["reasoning"]["effort"] == "disabled" and len(persistent_items(own)) == 2
    assert getattr(parent, "_persistent_set_aside", False) is False


def _reported_effort(child):
    from agent.subagents.child_run import _route_report
    route = _route_report(child)
    assert route is not None
    return route["reasoning_effort"]


@pytest.mark.parametrize("runtime", ["codex_responses", "codex_app_server"])
def test_a_delegated_subagent_runs_at_the_ordinary_effort(parent, monkeypatch, runtime):
    child = child_of(parent)
    try:
        assert child.reasoning_config == PERSISTENT and child._delegate_depth > 0  # the level is inherited
        child._delegate_route = {"backend": "default", "label": "worker"}
        child.api_mode = runtime
        if runtime == "codex_app_server":
            assert _codex_turn_effort(child, child.model) == "high"
        else:
            sent = request(child)
            assert sent["reasoning"]["effort"] == "high" and persistent_items(sent) == []
            assert child._wire_reasoning_config == {"enabled": True, "effort": "high"}
        _profile(monkeypatch, "low")
        assert _reported_effort(child) == "high"
    finally:
        child.close()
    assert request(parent)["reasoning"]["effort"] == "disabled"


def test_delegation_distinguishes_disabled_from_default_effort(parent, monkeypatch):
    child = child_of(parent)
    try:
        child._delegate_route = {"backend": "default", "label": "worker"}
        assert _reported_effort(child) is None  # no request yet
        _profile(monkeypatch, False)
        request(child)
        _profile(monkeypatch, "persistent")
        assert _reported_effort(child) == "none"
        request(child)
        _profile(monkeypatch, "low")
        assert _reported_effort(child) is None  # provider default
    finally:
        child.close()


def test_a_profile_that_says_persistent_gives_side_requests_the_default_effort(parent, monkeypatch):
    _profile(monkeypatch, "persistent")
    child = child_of(parent)
    try:
        sent = request(child)
        assert sent["reasoning"]["effort"] == "medium" and persistent_items(sent) == []  # never max, never disabled
    finally:
        child.close()


def test_a_side_request_at_another_level_is_sent_as_it_is(parent):
    child = child_of(parent)
    try:
        child.reasoning_config = {"enabled": True, "effort": "max"}
        assert request(child)["reasoning"]["effort"] == "max" and persistent_items(request(child)) == []
        child.reasoning_config = {"enabled": False, "effort": "persistent"}
        assert cpt.request_reasoning(child) == ({"enabled": False, "effort": "persistent"}, False)
    finally:
        child.close()


def test_the_background_review_fork_runs_at_the_ordinary_effort(parent):
    from agent.background_review import build_cache_parity_fork, release_cache_parity_fork
    first = request(parent)
    fork, _runtime, routed = build_cache_parity_fork(parent, {}, max_iterations=3)
    try:
        assert not routed and fork.reasoning_config == PERSISTENT and fork.session_id == parent.session_id
        sent = request(fork, MESSAGES + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "review"}])
        assert sent["reasoning"]["effort"] == "high" and persistent_items(sent) == []
    finally:
        release_cache_parity_fork(parent, fork, task="background_review")
    # The chat itself is untouched: its next request replays what it sent and adds nothing.
    again = request(parent)
    assert again["reasoning"]["effort"] == "disabled" and again["input"] == first["input"]


FOLLOW_UP = MESSAGES + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "by the way"}]


def test_a_btw_side_question_runs_at_the_ordinary_effort(parent, monkeypatch):
    """``/btw`` answers on a fork of the chat (origin ``side_question``): not the chat's own turn."""
    from agent import side_question
    first = request(parent)
    sent = {}

    def on_fork(fork):
        if fork is not None:
            assert fork._turn_origin == "side_question" and fork.reasoning_config == PERSISTENT
            monkeypatch.setattr(fork, "run_conversation", lambda **_kwargs: (
                sent.update(request(fork, FOLLOW_UP)) or {"final_response": "answer"}))

    assert side_question._answer_via_fork(parent, "what was that?", [dict(m) for m in MESSAGES], on_fork) == "answer"
    assert sent["reasoning"]["effort"] == "high" and persistent_items(sent) == []
    again = request(parent)
    assert again["reasoning"]["effort"] == "disabled" and again["input"] == first["input"]


@pytest.mark.parametrize("build", ["plugin_fork", "plugin_side_question"])
def test_a_plugin_fork_runs_at_the_ordinary_effort(parent, build):
    """A plugin's session fork (origin ``plugin_fork:<plugin id>``) and a plugin's side question."""
    import weakref

    from agent.background_review import build_cache_parity_fork, release_cache_parity_fork
    from agent.plugin_session_fork import PLUGIN_FORK_TASK
    from agent.side_question_request import SideQuestionCapture, _build_fork
    first = request(parent)
    if build == "plugin_fork":
        origin = f"{PLUGIN_FORK_TASK}:example"
        fork, _runtime, routed = build_cache_parity_fork(parent, {}, max_iterations=1, write_origin=origin)
        assert not routed
    else:
        origin = "side_question"
        fork = _build_fork(parent, SideQuestionCapture(
            parent_ref=weakref.ref(parent), messages=[dict(m) for m in MESSAGES], system_prompt="sys",
            system_prompt_static=None, tools=[], session_id=parent.session_id, turn_id="t", runtime=(), context=None))
    try:
        assert fork._turn_origin == origin and fork.reasoning_config == PERSISTENT
        sent = request(fork, FOLLOW_UP)
        assert sent["reasoning"]["effort"] == "high" and persistent_items(sent) == []
    finally:
        release_cache_parity_fork(parent, fork, task=origin)
    again = request(parent)
    assert again["reasoning"]["effort"] == "disabled" and again["input"] == first["input"]


def test_a_turn_of_the_chat_itself_carries_no_fork_origin(parent):
    """Only a fork names an origin on its agent. The turns Hermes starts in the chat itself (a finished
    delegation, a process notification, a wake-up) name theirs on the gateway event, never on the agent,
    so they stay the chat's own turns: Persistent."""
    from gateway.platforms.event import TURN_ORIGINS
    assert TURN_ORIGINS and parent._turn_origin is None and not cpt._side_request(parent)
    assert request(parent)["reasoning"]["effort"] == "disabled"


def test_an_answered_side_request_accepts_nothing_for_the_chat(parent):
    """The chat's Persistent request went unanswered and a side request of the same agent (here the
    iteration-limit summary) got an answer: the chat's own updates are still unanswered."""
    request(parent)
    assert cpt.UNSENT_ATTR in vars(parent)
    with cpt.iteration_summary_request(parent):
        assert request(parent, FOLLOW_UP)["reasoning"]["effort"] == "high"
    assert parent._persistent_set_aside is True
    cpt.request_accepted(parent)  # the summary's answer
    assert cpt.UNSENT_ATTR in vars(parent)
    assert request(parent)["reasoning"]["effort"] == "disabled" and parent._persistent_set_aside is False
    cpt.request_accepted(parent)  # the chat's own request, answered
    assert cpt.UNSENT_ATTR not in vars(parent)


@pytest.mark.parametrize("flag", ["_provider_fallback_active", "_pre_agent_fallback"])
def test_a_request_on_a_fallback_provider_runs_at_the_ordinary_effort(parent, flag):
    first = request(parent)
    setattr(parent, flag, True)
    on_fallback = request(parent)
    assert on_fallback["reasoning"]["effort"] == "high" and persistent_items(on_fallback) == []
    assert parent.reasoning_config == PERSISTENT  # the selection stays
    setattr(parent, flag, False)
    back = request(parent)
    assert back["reasoning"]["effort"] == "disabled" and back["input"] == first["input"]


def test_the_iteration_limit_summary_runs_at_the_ordinary_effort(parent, monkeypatch):
    first = request(parent)
    sent = {}
    monkeypatch.setattr(parent, "_interruptible_api_call", lambda kwargs: sent.update(kwargs) or object())
    monkeypatch.setattr(cch, "_summary_text", lambda agent, response, **kwargs: "summary")
    messages = MESSAGES + [{"role": "assistant", "content": "partial"}, {"role": "user", "content": "summarize"}]
    assert cch._codex_summary_attempt(parent, [dict(m) for m in messages], "rid")(0) == "summary"
    assert sent["reasoning"]["effort"] == "high" and "tools" not in sent and persistent_items(sent) == []
    assert getattr(parent, cpt.SUMMARY_ATTR) is False
    # No removal notice was recorded for the chat: its next turn is Persistent on the same prefix.
    back = request(parent)
    assert back["reasoning"]["effort"] == "disabled" and back["input"] == first["input"]


def test_desktop_auth_fallback_stays_ordinary_after_the_notice(monkeypatch, tmp_path):
    from tui_gateway import server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    (tmp_path / "config.yaml").write_text(
        "model: {default: gpt-6.3-astra, provider: missing-primary}\n"
        "agent: {reasoning_effort: high}\n"
        "fallback_providers:\n"
        "  - {provider: openai-codex, model: gpt-6.3-astra, api_key: fake}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tiers, "persistent_messages_for_model",
                        lambda *args: tiers._advertised_persistent_messages(CATALOG))
    agent = server._make_agent(
        "sid", "key", model_override=ROUTE["model"], provider_override="missing-primary",
        reasoning_config_override=dict(PERSISTENT), context_cwd_is_launch_artifact=False,
    )
    try:
        assert agent.provider == "openai-codex" and agent._pending_fallback_notice
        agent._emit_pending_fallback_notice()
        assert not agent._pending_fallback_notice
        sent = request(agent)
        assert sent["reasoning"]["effort"] == "high" and not persistent_items(sent)
        assert getattr(agent, cpt.STATE_ATTR, None) is None

        # An explicit one-turn pick is not itself a fallback. Restoring the old route is.
        snapshot = server._snapshot_agent_model_runtime(agent)
        agent.switch_model(new_model=ROUTE["model"], new_provider=ROUTE["provider"],
                           api_key=ROUTE["api_key"], base_url=CODEX_URL, api_mode=ROUTE["api_mode"])
        agent.reasoning_config = dict(PERSISTENT)
        assert len(persistent_items(request(agent))) == 2
        server._restore_agent_model_runtime(agent, snapshot)
        restored = request(agent)
        assert restored["reasoning"]["effort"] == "high" and not persistent_items(restored)
    finally:
        agent.close()


@pytest.mark.parametrize(("flag", "value"), [("side_agent", True), ("_memory_write_origin", "background_review")])
def test_background_agents_run_at_the_ordinary_effort(parent, flag, value):
    assert cpt.request_reasoning(parent) == (PERSISTENT, False)  # a chat's own agent: origin "assistant_tool"
    setattr(parent, flag, value)
    assert cpt.request_reasoning(parent) == ({"enabled": True, "effort": "high"}, True)
