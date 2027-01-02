"""Next-prompt suggestions on the live session agent (``agent/prompt_suggestion.py``).

A real parent ``AIAgent`` on a composer platform runs a turn against the capturing fake client of
``test_side_question_request``; the turn's finalizer keeps a capture, and the prediction request
then replays it: the request extends the turn's cached prefix byte for byte plus one user message,
is billed as ``prompt_suggestion``, and its reply is filtered into ghost text or dropped.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agent import background_review, prompt_suggestion
from agent.prompt_suggestion import (
    PROMPT, capture_after_turn, clean_suggestion, note_published, predict, take_capture,
)
from tests.agent.test_side_question_request import (
    _canon, _make_parent, _response, _run_parent_turn, _tool_call, _usage,
)

pytest_plugins = ["tests.agent.test_side_question_request"]


def _local_parent(**kwargs):
    return _make_parent(platform="cli", **kwargs)


def test_a_finished_local_turn_leaves_a_capture_and_the_prediction_extends_its_prefix(provider):
    parent = _local_parent(model="anthropic/claude-sonnet-4")
    _run_parent_turn(parent, provider)
    parent_last = provider.requests[-1]
    capture = take_capture(parent)
    assert capture is not None and capture.turn_id == parent._current_turn_id
    assert take_capture(parent) is None, "a capture is spent once"

    provider.replies.append(_response("now write the tests", usage=_usage()))
    assert predict(capture) == "now write the tests"

    side = provider.requests[-1]
    assert _canon({k: v for k, v in side.items() if k != "messages"}) == \
        _canon({k: v for k, v in parent_last.items() if k != "messages"}), "tools, reasoning, max_tokens changed"
    parent_msgs, side_msgs = _canon(parent_last["messages"]), _canon(side["messages"])
    assert side_msgs[:len(parent_msgs)] == parent_msgs
    assert side_msgs[-1] == {"role": "user", "content": PROMPT}
    assert len(side_msgs) == len(parent_msgs) + 2


def test_the_prediction_is_billed_as_its_own_task(provider, monkeypatch):
    billed = []
    original = background_review.release_cache_parity_fork

    def spy(parent, fork, **kwargs):
        billed.append(kwargs.get("task"))
        return original(parent, fork, **kwargs)

    monkeypatch.setattr(background_review, "release_cache_parity_fork", spy)
    parent = _local_parent()
    _run_parent_turn(parent, provider)
    provider.replies.append(_response("ship it", usage=_usage()))
    assert predict(take_capture(parent)) == "ship it"
    assert billed == ["prompt_suggestion"]


@pytest.mark.parametrize("surface", ["cli", "tui", "desktop"])
def test_every_composer_surface_gets_a_capture(provider, surface):
    parent = _make_parent(platform=surface)
    _run_parent_turn(parent, provider)
    assert take_capture(parent) is not None


@pytest.mark.parametrize("why, tweak", [
    ("messaging platform: no composer", lambda a: setattr(a, "platform", "telegram")),
    ("delegated child", lambda a: setattr(a, "_delegate_depth", 1)),
    ("cron run", lambda a: setattr(a, "platform", "cron")),
])
def test_turns_without_a_person_at_a_composer_leave_no_capture(provider, why, tweak):
    parent = _local_parent()
    tweak(parent)
    _run_parent_turn(parent, provider)
    assert take_capture(parent) is None, why


def test_the_setting_turns_it_off(provider, monkeypatch):
    monkeypatch.setattr(prompt_suggestion, "enabled", lambda: False)
    parent = _local_parent()
    _run_parent_turn(parent, provider)
    assert take_capture(parent) is None


def test_the_setting_defaults_on_and_reads_the_real_file():
    from hermes_cli.config import get_config_path

    assert prompt_suggestion.enabled() is True
    get_config_path().write_text("display:\n  prompt_suggestions: false\n", encoding="utf-8")
    assert prompt_suggestion.enabled() is False


def test_a_first_turn_without_tool_rounds_is_not_worth_a_request(provider):
    parent = _local_parent()
    _run_parent_turn(parent, provider, tool_round=False)
    assert take_capture(parent) is None, "one assistant reply in the whole conversation"


def test_a_provider_that_reports_no_cache_gets_no_request(provider):
    parent = _local_parent()
    provider.replies += [
        _response(tool_calls=[_tool_call()], finish_reason="tool_calls", usage=_usage(cached=0)),
        _response("Found it: the answer is 42.", usage=_usage(cached=0)),
    ]
    with patch("tools.calls.handle_function_call", return_value=json.dumps({"result": "42"})):
        parent.run_conversation("look this up")
    assert take_capture(parent) is None, "the prediction would replay the whole transcript uncached"


@pytest.mark.parametrize("base_url", [
    "http://127.0.0.1:18434/v1", "http://192.168.1.20:8000/v1", "http://ollama:11434/v1",
])
def test_a_model_on_a_local_server_gets_no_request(provider, base_url):
    """A local server answers a conversation from one slot or queue. The prediction would hold it
    for up to its timeout, and a message sent meanwhile is read again from the start."""
    parent = _local_parent()
    parent.base_url = base_url
    _run_parent_turn(parent, provider)
    assert take_capture(parent) is None


def test_a_provider_that_declares_its_cache_keeps_the_request_on_a_local_address(provider, monkeypatch):
    """An external process is addressed locally while the cache behind it is the hosted API's."""
    monkeypatch.setattr(prompt_suggestion, "declared_cache_spec", lambda provider, base_url="": "anthropic_spec")
    parent = _local_parent()
    parent.base_url = "http://127.0.0.1:18434/v1"
    _run_parent_turn(parent, provider)
    assert take_capture(parent) is not None


def _register_process_provider(provider, monkeypatch, declared, args_override):
    import providers
    from providers.base import ProviderProfile

    class _ProcessProfile(ProviderProfile):
        def create_client(self, **_kwargs):
            return provider.client

    profile = _ProcessProfile(name="test-process", auth_type="external_process", base_url="process://test-process",
                              process_command="test-process", process_args_env_var="TEST_PROCESS_ARGS",
                              supports_streaming=False)
    monkeypatch.setenv("TEST_PROCESS_ARGS", args_override)
    profile.prompt_cache_spec = "anthropic_spec"
    for name, value in declared.items():  # as an out-of-tree plugin declares it: after construction
        setattr(profile, name, value)
    monkeypatch.setitem(providers._REGISTRY, "test-process", profile)


@pytest.mark.parametrize("declared, args_override, expected", [
    ({}, "", None),
    ({"process_runs_own_tools": True}, "", None),
    ({"process_runs_own_tools": False}, "", "now write the tests"),
    ({"process_runs_own_tools": False}, "--tools Bash", None),
])
def test_an_external_process_predicts_only_when_it_runs_no_tools_of_its_own(
        provider, monkeypatch, declared, args_override, expected):
    _register_process_provider(provider, monkeypatch, declared, args_override)
    parent = _local_parent(provider="test-process", base_url="process://test-process")
    _run_parent_turn(parent, provider)
    capture = take_capture(parent)
    assert capture is not None
    sent = len(provider.requests)
    provider.replies.append(_response("now write the tests", usage=_usage()))

    assert predict(capture) == expected
    assert len(provider.requests) - sent == (0 if expected is None else 1)


@pytest.mark.parametrize("served_env, launch_args, expected", [
    ("TEST_PROCESS_ARGS=--tools Bash\n", "", None),
    ("", "--tools Bash", "now write the tests"),
], ids=["served-override-refuses", "launch-override-is-not-borrowed"])
def test_a_served_profiles_own_argv_override_decides_whether_it_predicts(
        provider, monkeypatch, tmp_path, served_env, launch_args, expected):
    """The launch takes its argv from the served profile's scope, so the tool-free check must too. The
    prediction runs after the turn's scope is gone, in the capture's context, as the gateway runs it."""
    import agent.secret_scope as ss
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    _register_process_provider(provider, monkeypatch, {"process_runs_own_tools": False}, launch_args)
    home = tmp_path / "profiles" / "served"
    home.mkdir(parents=True)
    (home / ".env").write_text(served_env, encoding="utf-8")
    ss.set_multiplex_active(True)
    try:
        home_token = set_hermes_home_override(str(home))
        scope_token = ss.set_secret_scope(ss.build_profile_secret_scope(home), profile_home=str(home))
        try:
            parent = _local_parent(provider="test-process", base_url="process://test-process")
            _run_parent_turn(parent, provider)
            capture = take_capture(parent)
        finally:
            ss.reset_secret_scope(scope_token)
            reset_hermes_home_override(home_token)
        assert capture is not None
        sent = len(provider.requests)
        provider.replies.append(_response("now write the tests", usage=_usage()))

        assert capture.context.run(predict, capture) == expected
        assert len(provider.requests) - sent == (0 if expected is None else 1)
    finally:
        ss.set_multiplex_active(False)


def test_a_later_turn_voids_the_earlier_capture(provider):
    parent = _local_parent()
    _run_parent_turn(parent, provider)
    stale = parent._prompt_suggestion_capture
    parent._current_turn_id = "a-newer-turn"
    assert stale is not None and take_capture(parent) is None


def test_capture_after_turn_clears_the_previous_turns_capture():
    agent = type("A", (), {"_persist_disabled": True, "_prompt_suggestion_capture": object()})()
    capture_after_turn(agent, [], "t")
    assert agent._prompt_suggestion_capture is None


def _next_turn(parent, user_text, n):
    """One more finished turn whose prompt was ``user_text``; its capture, or None (not predicted)."""
    parent._current_turn_id = f"turn-{n}"
    messages = [{"role": "user", "content": "start"}, {"role": "assistant", "content": "ok"},
                {"role": "user", "content": user_text}, {"role": "assistant", "content": "done"}]
    capture_after_turn(parent, messages, parent._current_turn_id)
    return take_capture(parent)


def test_unused_suggestions_back_off_to_one_turn_in_ten_until_one_is_taken(provider):
    parent = _local_parent()
    _run_parent_turn(parent, provider)  # a real turn's usage: the cache is warm
    predicted = []
    for n in range(40):
        capture = _next_turn(parent, f"something else {n}", n)
        predicted.append(capture is not None)
        if capture is not None:
            note_published(capture, "run the tests")
    assert predicted == [True] * 20 + ([False] * 9 + [True]) * 2

    assert _next_turn(parent, "Run the tests and the linter", 40) is not None, "taken (extended) resets it"
    assert _next_turn(parent, "something else", 41) is not None


def test_word_prefix_collision_does_not_count_as_taken(provider):
    parent = _local_parent()
    _run_parent_turn(parent, provider)
    for n in range(20):
        capture = _next_turn(parent, "yesterday's build failed", n)
        if capture is not None:
            note_published(capture, "yes")
    assert _next_turn(parent, "yesterday's build failed", 20) is None, "'yes' is not a prefix of 'yesterday'"


def test_finite_oneshot_turn_leaves_no_capture(provider, monkeypatch):
    parent = _local_parent()
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    _run_parent_turn(parent, provider)
    assert take_capture(parent) is None


def test_a_suggestion_that_was_never_published_is_not_a_miss(provider):
    parent = _local_parent()
    _run_parent_turn(parent, provider)
    assert all(_next_turn(parent, f"other {n}", n) is not None for n in range(30)), "nothing was offered"


_FORK = {"api_mode": "codex_responses", "base_url": "https://api.openai.com/v1"}


@pytest.mark.parametrize("why, fork, kwargs, lowered", [
    ("api.openai.com Responses, a GPT-6 model that reasoned harder", {}, {}, True),
    ("no effort chosen: the model's default is above low", {}, {"reasoning": {"summary": "auto"}}, True),
    ("chat completions: no cache-safe way", {"api_mode": "chat_completions"}, {}, False),
    ("a Responses proxy, not api.openai.com", {"base_url": "https://openrouter.ai/api/v1"}, {}, False),
    ("GPT-5.5 takes no configuration_update", {}, {"model": "gpt-5.5"}, False),
    ("already low", {}, {"reasoning": {"effort": "low"}}, False),
    ("reasoning off", {}, {"reasoning": None}, False),
])
def test_the_prediction_lowers_effort_only_where_the_cached_prefix_survives(why, fork, kwargs, lowered):
    from types import SimpleNamespace

    from agent.side_question_request import _append_effort_update

    prefix = [{"role": "user", "content": "look this up"}, {"role": "user", "content": PROMPT}]
    api_kwargs = {"model": "gpt-6.1-sol", "input": list(prefix), "reasoning": {"effort": "high", "summary": "auto"},
                  **kwargs}
    reasoning_before = api_kwargs["reasoning"]
    assert _append_effort_update(SimpleNamespace(**{**_FORK, **fork}), api_kwargs, "low") is lowered, why
    assert api_kwargs["input"][:2] == prefix and api_kwargs["reasoning"] == reasoning_before, "prefix untouched"
    assert api_kwargs["input"][2:] == ([{"type": "configuration_update", "reasoning": {"effort": "low"}}]
                                       if lowered else [])


def test_skip_cache_write_drops_only_the_trailing_prediction_breakpoint():
    from agent.side_question_request import _strip_trailing_cache_control

    prefix_msg = {"role": "assistant", "content": [{"type": "text", "text": "done", "cache_control": {"type": "ephemeral"}}]}
    tail_msg = {"role": "user", "content": [{"type": "text", "text": PROMPT, "cache_control": {"type": "ephemeral"}}]}
    api_kwargs = {"messages": [prefix_msg, tail_msg]}

    assert _strip_trailing_cache_control(api_kwargs) is True
    assert "cache_control" in api_kwargs["messages"][0]["content"][0], "prefix cache marker preserved"
    assert "cache_control" not in api_kwargs["messages"][1]["content"][0], "throwaway tail unmarked"


@pytest.mark.parametrize("raw, expected", [
    ("run the tests", "run the tests"),
    ('"commit and push it"', "commit and push it"),
    ("Suggestion: open a PR", "open a PR"),
    ("yes", "yes"),
    ("/compress", "/compress"),
    ("  NONE ", None),
    ("None.", None),
    ("", None),
    (None, None),
    ("line one\nline two", None),
    ("x " * 20, None),
    ("a" * 121, None),
    ("I'll run the tests now", None),
    ("Let me check the logs", None),
    ("Here's the diff", None),
    ("You can run pytest", None),
    ("[Background process 12 finished]", None),
    ("**run the tests**", None),
    ("look this up", None),  # the user's last message again
    ("LOOK THIS UP", None),
])
def test_clean_suggestion(raw, expected):
    messages = [{"role": "user", "content": "look this up"}, {"role": "assistant", "content": "Found it."}]
    assert clean_suggestion(raw, messages) == expected
