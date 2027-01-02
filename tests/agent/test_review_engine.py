"""Tests for the /review command engine — agent/review_engine.py.

Covers conversation snapshotting, reviewer-task composition,
auxiliary.review credential resolution, background dispatch through
delegate_task (including the internal per-call ``credentials_cfg``
override), and the shared dispatch-note formatter.
"""

import json
import time
from unittest.mock import MagicMock

import hermes_yaml as yaml
import pytest

import run_agent
from agent import review_engine as re_mod
from agent.review_engine import (
    build_review_task,
    format_dispatch_note,
    snapshot_recent_messages,
    start_review,
)
from agent.subagents import background as ad
from hermes_constants import get_hermes_home
from terminal_backends.process_registry import process_registry

@pytest.fixture(autouse=True)
def _clean_state():
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    yield
    deadline = time.monotonic() + 2.0
    while ad.active_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()

# ---------------------------------------------------------------------------
# snapshot_recent_messages
# ---------------------------------------------------------------------------

def test_snapshot_takes_last_ten_chat_messages_only():
    msgs = (
        [{"role": "system", "content": "sys"}]
        + [{"role": "user", "content": f"m{i}"} for i in range(15)]
        + [{"role": "tool", "content": "tool out"}]
    )
    snap = snapshot_recent_messages(msgs)
    assert len(snap) == 10
    assert snap[0]["text"] == "m5"
    assert snap[-1]["text"] == "m14"
    assert all(m["role"] == "user" for m in snap)

def test_snapshot_skips_toolcall_stub_assistant_messages():
    msgs = [
        {"role": "user", "content": "make a PR"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "x"}]},
        {"role": "tool", "content": "created"},
        {"role": "assistant", "content": "PR #123: https://example.com/pr/123"},
    ]
    snap = snapshot_recent_messages(msgs)
    assert [m["text"] for m in snap] == [
        "make a PR",
        "PR #123: https://example.com/pr/123",
    ]

def test_snapshot_handles_multimodal_content_lists():
    msgs = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "look at this"},
            {"type": "image_url", "image_url": {"url": "x"}},
        ],
    }]
    snap = snapshot_recent_messages(msgs)
    assert snap[0]["text"] == "look at this\n[image_url]"

def test_snapshot_caps_oversized_messages():
    msgs = [{"role": "user", "content": "x" * 50_000}]
    snap = snapshot_recent_messages(msgs)
    assert len(snap[0]["text"]) < 13_000
    assert snap[0]["text"].endswith("[... truncated ...]")

# ---------------------------------------------------------------------------
# build_review_task
# ---------------------------------------------------------------------------

def test_build_review_task_includes_excerpt_and_prompt():
    snap = [
        {"role": "user", "text": "review my PR"},
        {"role": "assistant", "text": "PR #99 opened"},
    ]
    prompt = "focus on security\n" + "keep these instructions intact " * 20
    goal, context = build_review_task(snap, prompt)
    assert goal.startswith("Review: focus on security ")
    assert len(goal) <= 80 and "\n" not in goal
    assert goal.endswith("…")
    assert re_mod._REVIEW_GOAL in context
    assert "[USER]" in context and "[PRIMARY AGENT]" in context
    assert "PR #99 opened" in context
    assert prompt.strip() in context

# ---------------------------------------------------------------------------
# auxiliary.review credential resolution
# ---------------------------------------------------------------------------

def test_load_review_credentials_cfg_reads_config(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"auxiliary": {"review": {
            "provider": "openrouter",
            "model": "anthropic/claude-opus-4.6",
        }}},
    )
    cfg = re_mod._load_review_credentials_cfg()
    assert cfg == {
        "provider": "openrouter",
        "model": "anthropic/claude-opus-4.6",
        "base_url": "",
        "api_key": "",
        "api_mode": "",
    }

def test_load_review_credentials_cfg_auto_means_inherit(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"auxiliary": {"review": {"provider": "auto", "model": ""}}},
    )
    assert re_mod._load_review_credentials_cfg() is None

def test_load_review_credentials_cfg_missing_section(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"auxiliary": {}}
    )
    assert re_mod._load_review_credentials_cfg() is None

# ---------------------------------------------------------------------------
# delegate_task credentials_cfg override (the internal /review routing hook)
# ---------------------------------------------------------------------------

def _fake_parent():
    parent = MagicMock()
    parent._delegate_depth = 0
    parent.session_id = "review-parent-sess"
    parent._interrupt_requested = False
    parent._active_children = []
    parent._active_children_lock = None
    return parent

def test_delegate_task_credentials_cfg_overrides_delegation_config(monkeypatch):
    """The per-call credentials_cfg dict must reach the credential resolver
    instead of the global delegation config section."""
    import agent.subagents.spawn as dt

    seen = {}

    def fake_resolve(cfg, parent_agent):
        seen["cfg"] = cfg
        return {
            "model": cfg.get("model"), "provider": None, "base_url": None,
            "api_key": None, "api_mode": None, "command": None, "args": None,
        }

    fake_child = MagicMock()
    fake_child._delegate_role = "leaf"
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", fake_resolve)
    monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: fake_child)
    monkeypatch.setattr(
        dt, "_run_single_child",
        lambda *a, **k: {
            "task_index": 0, "status": "completed", "summary": "ok",
            "api_calls": 1, "duration_seconds": 0.1, "model": "m",
            "exit_reason": "completed",
        },
    )

    override = {"provider": "openrouter", "model": "review-model-x"}
    out = dt.delegate_task(
        goal="review this",
        background=True,
        parent_agent=_fake_parent(),
        credentials_cfg=override,
    )
    parsed = json.loads(out)
    assert parsed["status"] == "dispatched"
    assert seen["cfg"] == override

# ---------------------------------------------------------------------------
# start_review end-to-end through the async delegation rail
# ---------------------------------------------------------------------------

def test_start_review_dispatches_background_and_completes(monkeypatch):
    import agent.subagents.spawn as dt

    captured = {}

    def fake_run_single_child(task_index, goal, child=None, parent_agent=None, **kw):
        captured["goal"] = goal
        return {
            "task_index": 0, "status": "completed",
            "summary": "REVIEW: looks good", "api_calls": 2,
            "duration_seconds": 0.1, "model": "m", "exit_reason": "completed",
        }

    fake_child = MagicMock()
    fake_child._delegate_role = "leaf"
    creds = {
        "model": "m", "provider": None, "base_url": None, "api_key": None,
        "api_mode": None, "command": None, "args": None,
    }
    built = {}

    def fake_build(**kw):
        built.update(kw)
        return fake_child

    monkeypatch.setattr(dt, "_build_child_agent", fake_build)
    monkeypatch.setattr(dt, "_run_single_child", fake_run_single_child)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: creds)
    monkeypatch.setattr(re_mod, "_load_review_credentials_cfg", lambda: None)

    msgs = [
        {"role": "user", "content": "open a PR for the fix"},
        {"role": "assistant", "content": "PR #77 opened: https://x/pull/77"},
    ]
    result = start_review(_fake_parent(), msgs, "check the tests")
    assert result["status"] == "dispatched"

    # The reviewer briefing carries the conversation excerpt + user prompt.
    assert "PR #77 opened" in built["context"]
    assert "check the tests" in built["context"]
    assert built["goal"].startswith("Review: ")
    assert re_mod._REVIEW_GOAL in built["context"]

    # The completion re-enters via the shared queue like any subagent.
    deadline = time.monotonic() + 5.0
    evt = None
    while time.monotonic() < deadline:
        try:
            evt = process_registry.completion_queue.get(timeout=0.2)
            break
        except Exception:
            continue
    assert evt is not None and evt["type"] == "async_delegation"
    assert evt["results"][0]["summary"] == "REVIEW: looks good"

def test_start_review_rejects_empty_conversation():
    with pytest.raises(ValueError, match="empty"):
        start_review(_fake_parent(), [], "")

def test_start_review_requires_agent():
    with pytest.raises(ValueError, match="No active agent"):
        start_review(None, [{"role": "user", "content": "x"}], "")

# ---------------------------------------------------------------------------
# collect_parent_loaded_skills — reviewer inherits the parent's working skills
# ---------------------------------------------------------------------------

def test_collect_skills_from_preloaded_prompt_and_history():
    from agent.review_engine import collect_parent_loaded_skills

    parent = MagicMock()
    parent.ephemeral_system_prompt = (
        '[IMPORTANT: The user launched this CLI session with the '
        '"hermes-agent-dev" skill preloaded. Treat its instructions as '
        'active guidance for the duration of this session unless the user '
        'overrides them.]'
    )
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "skill_view",
                          "arguments": '{"name": "github-pr-workflow"}'}},
            # reference-file read of an already-counted skill: skipped
            {"function": {"name": "skill_view",
                          "arguments": '{"name": "hermes-agent-dev", '
                                       '"file_path": "references/x.md"}'}},
            {"function": {"name": "read_file",
                          "arguments": '{"path": "/tmp/x"}'}},
        ]},
        # duplicate load coalesces
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "skill_view",
                          "arguments": '{"name": "github-pr-workflow"}'}},
        ]},
    ]
    names = collect_parent_loaded_skills(parent, msgs)
    assert names == ["hermes-agent-dev", "github-pr-workflow"]

def test_collect_skills_empty_when_none_loaded():
    from agent.review_engine import collect_parent_loaded_skills

    parent = MagicMock()
    parent.ephemeral_system_prompt = None
    assert collect_parent_loaded_skills(parent, [
        {"role": "user", "content": "hi"},
    ]) == []

def test_collect_skills_caps_at_limit():
    from agent.review_engine import collect_parent_loaded_skills

    parent = MagicMock()
    parent.ephemeral_system_prompt = ""
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "skill_view",
                          "arguments": json.dumps({"name": f"skill-{i}"})}}
        ]}
        for i in range(15)
    ]
    import inspect
    cap = inspect.signature(collect_parent_loaded_skills).parameters["limit"].default
    assert len(collect_parent_loaded_skills(parent, msgs)) == cap < 15

def test_start_review_threads_loaded_skills_into_context(monkeypatch):
    import agent.subagents.spawn as dt

    fake_child = MagicMock()
    fake_child._delegate_role = "leaf"
    creds = {
        "model": "m", "provider": None, "base_url": None, "api_key": None,
        "api_mode": None, "command": None, "args": None,
    }
    built = {}

    def fake_build(**kw):
        built.update(kw)
        return fake_child

    monkeypatch.setattr(dt, "_build_child_agent", fake_build)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: creds)
    monkeypatch.setattr(
        dt, "_run_single_child",
        lambda *a, **k: {
            "task_index": 0, "status": "completed", "summary": "ok",
            "api_calls": 1, "duration_seconds": 0.1, "model": "m",
            "exit_reason": "completed",
        },
    )
    monkeypatch.setattr(re_mod, "_load_review_credentials_cfg", lambda: None)

    parent = _fake_parent()
    parent.ephemeral_system_prompt = (
        'session with the "hermes-agent-dev" skill preloaded.'
    )
    msgs = [
        {"role": "user", "content": "open a PR"},
        {"role": "assistant", "content": "PR #9 opened"},
    ]
    result = start_review(parent, msgs, "")
    assert result["status"] == "dispatched"
    assert "hermes-agent-dev" in built["context"]
    assert "skill_view" in built["context"]

# ---------------------------------------------------------------------------
# Workspace context files — ALL subagents (reviewer included) get AGENTS.md
# et al. in their child system prompt (agent/subagents/spawn.py)
# ---------------------------------------------------------------------------

def test_child_system_prompt_embeds_workspace_context(tmp_path):
    """Real file I/O through the same loader the main system prompt uses."""
    from agent.subagents.spawn import _build_child_system_prompt

    workspace = tmp_path / "proj"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text(
        "# Project Rules\nAll fixes must cover sibling call sites.\n"
    )
    prompt = _build_child_system_prompt(workspace_path=str(workspace))
    assert "sibling call sites" in prompt

# ---------------------------------------------------------------------------
# Registry sync: `review` must be a first-class slot in every aux-task surface
# ---------------------------------------------------------------------------

def test_review_registered_in_every_aux_surface():
    """The /review slot must appear in every aux-model picker registry.

    Same contract as curator's registry test in tests/agent/test_curator.py:
    DEFAULT_CONFIG schema, CLI picker (_AUX_TASKS), and dashboard REST
    allowlist (_AUX_TASK_SLOTS). The desktop and web AUX_TASKS tsx arrays
    mirror _AUX_TASK_SLOTS by convention (shared "Must match" comments).
    """
    from hermes_cli.config import DEFAULT_CONFIG
    from hermes_cli.main_provider_setup import _AUX_TASKS
    from hermes_cli.web_server_config import _AUX_TASK_SLOTS

    assert "review" in DEFAULT_CONFIG["auxiliary"], \
        "review missing from DEFAULT_CONFIG['auxiliary']"

    aux_keys = {k for k, _name, _desc in _AUX_TASKS}
    assert "review" in aux_keys, "review missing from _AUX_TASKS (CLI picker)"

    assert "review" in _AUX_TASK_SLOTS, \
        "review missing from _AUX_TASK_SLOTS (dashboard REST API)"

# ---------------------------------------------------------------------------
# format_dispatch_note
# ---------------------------------------------------------------------------

def test_format_dispatch_note_dispatched():
    prompt = "security\n" * 100
    note = format_dispatch_note(
        {"status": "dispatched", "review_model": "opus"}, prompt
    )
    assert "security" not in note and "\n" not in note
    assert len(note) < 80


def test_format_dispatch_note_sync_renders_summary_not_json():
    """The sync fallback must hand chat surfaces the reviewer's markdown, not the transport dict.

    Regression: ``json.dumps`` on the ``results`` list leaked ``[{"task_index": ...}]``
    and left every newline as a literal ``\n``, so Discord/Slack rendered the whole
    review as one line with dead fences, headings and lists.
    """
    summary = (
        "## Review: Calibre library\n\n"
        "**Bottom line:** the inventory numbers are real.\n\n"
        "### What checks out\n\n"
        "- 1,223 books in `metadata.db`\n"
        "- 627 distinct books\n\n"
        "```python\n# Assume 12 clusters\nclusters = 12\n```"
    )
    result = {
        "status": "completed",
        "review_model": "deepseek-v4.1-flash",
        "results": [{"task_index": 0, "status": "completed", "summary": summary, "error": None}],
    }

    note = format_dispatch_note(result, "")

    assert (chr(92) + "n") not in note, "newlines must be real, not JSON escapes"
    assert "task_index" not in note and "summary" not in note, "transport envelope leaked"
    assert '"status"' not in note and '"completed"' not in note
    assert summary in note
    lines = note.splitlines()
    assert "## Review: Calibre library" in lines
    assert "- 1,223 books in `metadata.db`" in lines
    assert "clusters = 12" in lines


def test_format_dispatch_note_sync_surfaces_error_and_bare_dict():
    failed = format_dispatch_note(
        {"status": "completed", "results": [{"task_index": 0, "status": "failed", "summary": None, "error": "boom"}]},
        "",
    )
    assert "boom" in failed

    partial = format_dispatch_note(
        {"status": "completed", "results": [{"task_index": 0, "status": "timeout", "summary": "## Half a review",
                                             "error": "no activity for 300s; it was stopped."}]},
        "",
    )
    assert "## Half a review" in partial and "no activity for 300s" in partial
    assert "Review completed" not in partial

    bare = format_dispatch_note({"status": "completed", "summary": "## Solo\n\nok", "results": None}, "")
    assert "## Solo\n\nok" in bare


def test_format_dispatch_note_sync_reads_the_child_status_for_an_interrupt():
    """A reviewer interrupted before any text carries only ``status`` and the loop's placeholder."""
    from types import SimpleNamespace

    from agent.subagents.child_run import _SchemaOutcome, _build_result_entry

    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")
    result = {"final_response": "Operation interrupted.", "completed": False, "interrupted": True,
              "messages": [{"role": "user", "content": "review"},
                           {"role": "assistant", "content": "Operation interrupted."}]}
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))

    note = format_dispatch_note({"status": "completed", "results": [entry]}, "")

    assert "Review completed" not in note
    assert "Review stopped early" in note and "interrupted" in note.split("results:", 1)[1].replace(
        "Operation interrupted.", "")


def test_format_dispatch_note_sync_keeps_the_stop_reason_past_the_cap():
    reason = "no activity for 300s; it was stopped."
    entry = {"task_index": 0, "status": "timeout", "summary": "## Long review\n" + "finding " * 1000, "error": reason}

    note = format_dispatch_note({"status": "completed", "results": [entry]}, "")

    assert note.endswith(f"⚠ Review stopped early: {reason}")
    assert "## Long review" in note and len(note.split("results:\n", 1)[1]) <= 4000


def test_format_dispatch_note_sync_warns_on_incomplete_non_budget_stop():
    from types import SimpleNamespace

    from agent.subagents.child_run import _SchemaOutcome, _build_result_entry

    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")
    result = {
        "final_response": "## Partial review",
        "completed": False,
        "failed": False,
        "interrupted": False,
        "turn_exit_reason": "redirect_restart_limit_exceeded",
        "failure_reason": "loop_error",
        "messages": [{"role": "user", "content": "review"},
                     {"role": "assistant", "content": "## Partial review"}],
    }
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["exit_reason"] == "incomplete" and not entry["truncated"]

    note = format_dispatch_note({"status": "completed", "results": [entry]}, "")
    assert "Review stopped early" in note
    assert "Review completed" not in note
    assert "stopped before finishing" in note
    assert "iteration budget" not in note

    budget_entry = {"task_index": 0, "status": "completed", "exit_reason": "max_iterations",
                    "truncated": True, "summary": "## Budget review"}
    budget_note = format_dispatch_note({"status": "completed", "results": [budget_entry]}, "")
    assert "Review stopped early" in budget_note
    assert "iteration budget" in budget_note


# ---------------------------------------------------------------------------
# reviewer reasoning effort
# ---------------------------------------------------------------------------

class _Built(RuntimeError):
    pass


def _reviewer_reasoning(monkeypatch, config, prompt=""):
    """The ``reasoning_config`` the reviewer agent is really constructed with under *config*."""
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    built = {}

    def construct(**kwargs):
        built.update(kwargs)
        raise _Built

    monkeypatch.setattr(run_agent, "AIAgent", construct)
    parent = _fake_parent()
    parent.model, parent.provider, parent.base_url, parent.api_key = "m", "custom", "http://127.0.0.1:9/v1", "k"
    parent.api_mode, parent.acp_command, parent.acp_args = "chat_completions", None, []
    parent.reasoning_config, parent._fallback_chain = {"enabled": True, "effort": "xhigh"}, []
    with pytest.raises(_Built):
        start_review(parent, [{"role": "user", "content": "check the parser"}], prompt)
    return built["reasoning_config"]


@pytest.mark.parametrize(("effort", "expected"), [
    ("medium", {"enabled": True, "effort": "medium"}),
    (False, {"enabled": False}),
    ("hgih", {"enabled": True, "effort": "max"}),
])
def test_review_effort_beats_the_delegation_effort(monkeypatch, effort, expected):
    config = {"auxiliary": {"review": {"reasoning_effort": effort}}, "delegation": {"reasoning_effort": "max"}}
    assert _reviewer_reasoning(monkeypatch, config) == expected


@pytest.mark.parametrize(("prompt", "effort"), [
    ("--deep focus on errors", "high"), ("--quick", "low"), ("does --deep work?", "medium"),
])
def test_depth_flag_beats_the_configured_review_effort(monkeypatch, prompt, effort):
    config = {"auxiliary": {"review": {"reasoning_effort": "medium"}}}
    assert _reviewer_reasoning(monkeypatch, config, prompt) == {"enabled": True, "effort": effort}
