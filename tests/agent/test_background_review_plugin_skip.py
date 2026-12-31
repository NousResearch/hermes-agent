"""``pre_background_review`` lets a plugin drop skill work from AUTOMATIC reviews.

The hook sees the fork's resolved runtime before any request. ``{"action": "skip_skills"}``
skips a skill-only review outright and turns a memory/combined review memory-only with
``skill_manage`` undispatchable (even when ``extra_tools`` names it). ``/refine`` never asks.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import agent.background_review as bg
from hermes_cli.plugins import _dispatch_pre_tool_call_hooks


def _fork():
    return SimpleNamespace(
        model="small-model", provider="openrouter", base_url="https://x", api_mode="chat_completions",
        _memory_enabled=True, _user_profile_enabled=False, _fallback_chain=[],
        run_conversation=MagicMock(), _session_messages=[], release_clients=MagicMock(),
    )


def _drive(hook_results, *, review_memory, explicit=False, task_cfg=None, prompt="SKILL OR COMBINED PROMPT"):
    fork = _fork()
    parent = SimpleNamespace(model="big-model", provider="anthropic", session_id="s1", platform="cli")
    hook_calls, admitted = [], []

    def fake_invoke(name, **kwargs):
        if name != "pre_background_review":
            return []
        hook_calls.append((name, kwargs))
        return hook_results

    def check_dispatch(**_):
        admitted.append({name for name in ("memory", "skill_manage", "extra")
                         if _dispatch_pre_tool_call_hooks(name, {})[0] is None})

    fork.run_conversation.side_effect = check_dispatch

    with patch.object(bg, "build_cache_parity_fork", return_value=(fork, {}, True)), \
         patch("hermes_cli.plugins.invoke_hook", fake_invoke), \
         patch.object(bg, "_track_review_fork", lambda *a, **k: None), \
         patch.object(bg, "_record_review_usage_to_parent", lambda *a, **k: None):
        bg._run_review_fork(parent, [], prompt, task_cfg, None,
                            bg._ReviewForkState(), review_memory=review_memory, explicit=explicit)
    return fork, hook_calls, admitted


def test_skill_only_automatic_review_is_skipped_before_inference_and_refine_is_not():
    fork, calls, _ = _drive([{"action": "skip_skills"}], review_memory=False)
    assert fork.run_conversation.call_count == 0
    assert [name for name, _ in calls] == ["pre_background_review"]
    assert calls[0][1]["model"] == "small-model" and calls[0][1]["provider"] == "openrouter"
    assert calls[0][1]["parent_model"] == "big-model" and calls[0][1]["routed"] is True
    assert not {"base_url", "api_key", "fallback_chain"} & calls[0][1].keys()  # no credentials/endpoints

    fork, calls, _ = _drive([{"action": "skip_skills"}], review_memory=False, explicit=True)
    assert calls == [] and fork.run_conversation.call_count == 1

    # Memory that only joined a short chat's skill review goes with it.
    fork, _calls, _ = _drive([{"action": "skip_skills"}], review_memory=True, prompt=bg._SHORT_CHAT_REVIEW_PROMPT)
    assert fork.run_conversation.call_count == 0


@pytest.mark.parametrize("hook_results, skipped", [([{"action": "skip_skills"}], True), ([], False)])
def test_combined_review_runs_memory_only_without_skill_manage(hook_results, skipped):
    cfg = {"extra_tools": ["skill_manage", "extra", "{missing}"]}
    fork, _calls, admitted = _drive(hook_results, review_memory=True, task_cfg=cfg)
    assert fork.run_conversation.call_count == 1
    message = fork.run_conversation.call_args.kwargs["user_message"]
    assert {"memory", "extra"} <= admitted[0]
    assert ("skill_manage" in admitted[0]) is not skipped
    assert message.startswith(bg._MEMORY_REVIEW_PROMPT) is skipped
    assert ("skill_manage" in message.split("Exception —")[-1]) is not skipped


def test_overlapping_sessions_both_apply_the_review_policy():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from hermes_cli.plugins import PluginManager

    manager = PluginManager()
    entered, release = Event(), Event()
    decision = {"action": "skip_skills"}

    def guard(*, session_id, **_):
        if session_id == "first":
            entered.set()
            assert release.wait(10)
        return decision

    manager._hooks["pre_background_review"] = [guard]
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(manager.invoke_hook, "pre_background_review", session_id="first")
        try:
            assert entered.wait(5)
            assert manager.invoke_hook("pre_background_review", session_id="second") == [decision]
        finally:
            release.set()
        assert first.result() == [decision]
