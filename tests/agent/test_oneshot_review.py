"""One-shot runs (``hermes chat -q``/``-Q``): the opt-in one-shot learning mode, the standing
``focus`` for automatic reviews, and ``-Q`` stdout staying clean.
"""

from __future__ import annotations

import types

import pytest

from agent import background_review as br
from agent import oneshot_footprint


@pytest.fixture
def oneshot(monkeypatch):
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")


@pytest.fixture
def interactive(monkeypatch):
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)


def _cfg(monkeypatch, **task):
    enabled = task.pop("enabled", True)
    monkeypatch.setattr(br, "load_background_review_settings", lambda: (enabled, dict(task)))
    monkeypatch.setattr(br, "_background_review_task_config", lambda task_cfg=None: task_cfg if isinstance(task_cfg, dict) else dict(task))


def _tools(*names):
    return [{"type": "function", "function": {"name": n}} for n in names]


# ── opt-in one-shot learning ──────────────────────────────────────────────────


def test_oneshot_learning_switches_only_the_skills_guidance(oneshot, monkeypatch):
    _cfg(monkeypatch)
    assert oneshot_footprint.oneshot_skills_guidance() == oneshot_footprint.ONESHOT_SKILLS_LOAD_GUIDANCE
    _cfg(monkeypatch, oneshot_learning=True)
    assert "skill_manage(action='patch')" in oneshot_footprint.oneshot_skills_guidance()


def test_interactive_sessions_are_untouched(interactive, monkeypatch):
    _cfg(monkeypatch, oneshot_learning=True)
    assert oneshot_footprint.oneshot_skills_guidance() == ""
    assert br.oneshot_memory_review_due(types.SimpleNamespace(_skill_nudge_interval=10), 50) is False


@pytest.mark.parametrize(("cfg", "calls", "due"), [
    ({}, 40, False),                                                       # default: off
    ({"oneshot_learning": True}, 9, False),                                # trivial run: no fork
    ({"oneshot_learning": True}, 10, True),                                # substantive run
    ({"oneshot_learning": True, "oneshot_min_tool_calls": 3}, 3, True),
    ({"oneshot_learning": True, "enabled": False}, 40, False),             # reviews disabled wins
])
def test_oneshot_memory_review_due(oneshot, monkeypatch, cfg, calls, due):
    _cfg(monkeypatch, **cfg)
    assert br.oneshot_memory_review_due(types.SimpleNamespace(_skill_nudge_interval=10), calls) is due


def test_settle_memory_review_adds_a_review_only_where_one_can_run(oneshot, monkeypatch):
    _cfg(monkeypatch, oneshot_learning=True, oneshot_min_tool_calls=1)
    messages = [{"role": "user", "content": "go"}, {"role": "tool", "content": "x"}]

    def agent(**over):
        return types.SimpleNamespace(**{"_skill_nudge_interval": 10, "skip_background_review": False,
                                        "valid_tool_names": {"memory"}, "_memory_store": object(), **over})
    assert br.settle_memory_review(agent(), messages, False) is True
    assert br.settle_memory_review(agent(skip_background_review=True), messages, False) is False  # cron
    assert br.settle_memory_review(agent(valid_tool_names=set()), messages, False) is False
    assert br.settle_memory_review(agent(_memory_store=None), messages, False) is False
    assert br.settle_memory_review(agent(skip_background_review=True), [], True) is True  # already due: unchanged


def test_turn_tool_call_count_counts_batched_calls_of_this_turn_only():
    earlier = [{"role": "user", "content": "old"}, {"role": "assistant", "tool_calls": [1]},
               {"role": "tool", "content": "x"}, {"role": "assistant", "content": "done"}]
    batched = [{"role": "user", "content": "now"},
               {"role": "assistant", "tool_calls": list(range(11))}]
    batched += [{"role": "tool", "content": str(i)} for i in range(11)]
    batched += [{"role": "assistant", "content": "answer"}]
    assert br.turn_tool_call_count(earlier + batched) == 11   # one iteration, eleven calls
    assert br.turn_tool_call_count(earlier) == 1
    assert br.turn_tool_call_count([]) == 0


# ── standing focus for automatic reviews ──────────────────────────────────────


def _prompt(**kw):
    agent = types.SimpleNamespace(_MEMORY_REVIEW_PROMPT="review memory", _SKILL_REVIEW_PROMPT="review skills",
                                  _COMBINED_REVIEW_PROMPT="review both")
    _target, prompt = br.spawn_background_review_thread(agent, [], review_memory=True, review_skills=True, **kw)
    return prompt


def test_configured_focus_applies_to_automatic_reviews_only():
    cfg = {"focus": "  measure the workflow's cost  "}
    assert _prompt(task_cfg=cfg).endswith("measure the workflow's cost")
    assert _prompt(task_cfg={}) == "review both"
    explicit = _prompt(task_cfg=cfg, focus="save the deploy steps", explicit=True)
    assert "save the deploy steps" in explicit and "measure the workflow" not in explicit


# ── -Q stdout stays clean ─────────────────────────────────────────────────────


def test_quiet_run_logs_review_summary_instead_of_printing(caplog):
    printed = []
    agent = types.SimpleNamespace(suppress_status_output=True, background_review_callback=None,
                                  _safe_print=lambda *a, **k: printed.append(a))
    with caplog.at_level("INFO", logger=br.logger.name):
        br._publish_review_summary(agent, ["Memory updated"])
    assert printed == [] and "Memory updated" in caplog.text
    agent.suppress_status_output = False
    br._publish_review_summary(agent, ["Memory updated"])
    assert len(printed) == 1
