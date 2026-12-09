"""Each child's context-file truncation notice is its own: shown once, under its own prefix.

``_truncate_content`` queues warnings on a ContextVar list. Children are built one after another
on the parent's thread, so every child's warning landed on the SAME list in the parent's context;
the dispatcher runs each child in ``copy_context()`` (a copy that shares that list object), and the
first child to build its own system prompt drained all of them. Five children printed five copies
of the warning, every one labelled ``[subagent-0]``, and the other children printed none.
"""

import contextvars
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.prompt_builder import drain_truncation_warnings
from agent.subagents.spawn import _build_child_agent


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    drain_truncation_warnings()
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    yield
    drain_truncation_warnings()


def _parent():
    parent = MagicMock()
    parent.base_url, parent.provider = "https://fixture.invalid/v1", "custom"
    parent.api_key, parent.api_mode, parent.model = "fixture-only", "chat_completions", "fixture-model"
    parent.platform, parent._session_db, parent._delegate_depth = "cli", None, 0
    parent._active_children, parent._active_children_lock = [], threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    parent._client_kwargs, parent.client = {}, None
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent.enabled_toolsets, parent.disabled_toolsets, parent.request_overrides = ["terminal", "file"], [], {}
    parent._custom_providers = []
    # No resolvable window: every child truncates a 30K AGENTS.md at the 20K floor.
    parent.context_compressor = SimpleNamespace(
        model=parent.model, provider=parent.provider, base_url=parent.base_url, context_length=None,
    )
    return parent


def test_each_child_reports_its_own_truncation_once(tmp_path):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("# Rules\n" + "x" * 30_000)
    parent, children = _parent(), []

    def _factory(*_a, **_kw):
        children.append(child := MagicMock())
        return child

    with (
        patch("run_agent.AIAgent", side_effect=_factory),
        patch("agent.subagents.spawn._resolve_workspace_hint", return_value=str(ws)),
        patch("agent.subagents.config._load_config", return_value={}),
    ):
        for i in range(3):
            _build_child_agent(
                task_index=i, goal=f"g{i}", context=None, toolsets=None, model=None,
                max_iterations=5, task_count=3, parent_agent=parent,
            )

    # Nothing is left on the building context for a dispatched child (whose copy_context() shares the
    # list) or the parent's next prompt rebuild to drain as its own.
    assert contextvars.copy_context().run(drain_truncation_warnings) == []
    assert drain_truncation_warnings() == []
    # Each child emitted exactly its own notice, through its own status rail (its log_prefix).
    for child in children:
        emitted = [c.args[0] for c in child._emit_diagnostic_status.call_args_list]
        assert len(emitted) == 1 and "AGENTS.md" in emitted[0] and "TRUNCATED" in emitted[0], emitted
