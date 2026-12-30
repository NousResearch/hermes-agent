"""A steer accepted after a child's last delivery boundary is one typed fact, ``missed_steer``: the child's summary
(exact JSON when schema-valid) never carries it, and every consumer that flattens the entry to text renders the note
from that field exactly once, redacted for its sink."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.completion_notices.rendering import _format_async_delegation
from agent.subagents import results
from agent.subagents.background import completion_event
from agent.subagents.child_run import _ChildRun
from agent.subagents.progress import format_subagent_complete_failure
from agent.subagents.redaction import redact_completion_event
from agent.subagents.registry import steer_subagent
from tests.tools.test_delegate_output_schema import _StubChild, _StubParent
from tests.tools.test_delegated_output_redaction import SECRET

NOTE = "steer did not land"
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "notes": {"type": "string"}},
          "required": ["city"]}
# Longer than the 500-char ``subagent.complete`` summary clip, so a note inside the clip would be cut off.
ANSWER = json.dumps({"city": "Berlin", "notes": "n" * 800})


class _SchemaChild(_StubChild):
    """A schema-valid child whose steer misses its last boundary, in either order: handed back by the turn
    finalizer (``pending_steer``) or accepted by the registry after the last tool batch and drained at close."""

    _delegate_output_schema = SCHEMA

    def __init__(self, steer, ordering):
        super().__init__([ANSWER])
        self.steer_text, self.ordering, self._pending = steer, ordering, []
        if ordering == "registry":
            self._subagent_id = "sid-missed-steer"

    def steer(self, text):
        self._pending.append(text)
        return True

    def _drain_pending_steer(self):
        text, self._pending = "\n".join(self._pending) or None, []
        return text

    def run_conversation(self, user_message, task_id=None, **kwargs):
        result = super().run_conversation(user_message, task_id=task_id, **kwargs)
        if self.ordering == "finalizer":
            result["pending_steer"] = self.steer_text
        else:  # accepted while the child is past its last tool batch: only the close-time drain can see it
            assert steer_subagent(self._subagent_id, self.steer_text) is True
        return result


class _Parent(_StubParent):
    session_id = "parent-session"

    def __init__(self):
        self._memory_manager = SimpleNamespace(on_delegation=Mock())


@pytest.fixture
def hooks(monkeypatch):
    import hermes_cli.plugins
    hook = Mock(return_value=[])
    monkeypatch.setattr(hermes_cli.plugins, "invoke_hook", hook)
    monkeypatch.setattr("agent.subagents.config._load_config", lambda: {"max_summary_chars": 4000})
    return hook


def _run(steer, ordering):
    events, parent = [], _Parent()
    child = _SchemaChild(steer, ordering)
    child.tool_progress_callback = lambda event, **kw: events.append((event, kw))
    entry = results._run_child_lifecycle(0, "find the city", child, parent)
    complete = next(kw for name, kw in events if name == "subagent.complete")
    return entry, complete, parent


def _notices(entry):
    single, _r, _s = completion_event({"delegation_id": "d", "goal": "g", "dispatched_at": 1.0}, entry, entry["status"])
    batch, _r, _s = completion_event({"delegation_id": "d", "goals": ["g"], "is_batch": True, "dispatched_at": 1.0},
                                     {"results": [entry]}, entry["status"])
    return single, batch


@pytest.mark.parametrize("ordering", ["finalizer", "registry"])
def test_every_consumer_renders_the_typed_missed_steer_once(ordering, hooks):
    entry, complete, parent = _run("use metric units", ordering)

    # The validated deliverable stays exact; the steer is only the typed field.
    assert entry["schema_valid"] is True and entry["missed_steer"] == "use metric units"
    assert json.loads(entry["summary"]) == json.loads(ANSWER) and NOTE not in entry["summary"]
    assert "missed_steer_beside" not in entry

    # subagent.complete: the note rides after the clipped text, so neither clip cuts it off; the typed field rides
    # beside it so line renderers (CLI tree echo, gateway notice) need not parse the text.
    assert complete["missed_steer"] == "use metric units"
    for key, clip in (("preview", 160), ("summary", 500)):
        assert complete[key].startswith(ANSWER[:clip]) and complete[key].count(NOTE) == 1
        assert complete[key].endswith("use metric units]")

    memory = parent._memory_manager.on_delegation.call_args.kwargs["result"]
    stop = next(c.kwargs for c in hooks.call_args_list if c.args[0] == "subagent_stop")
    for text in (memory, stop["child_summary"]):
        assert text.count(NOTE) == 1 and "use metric units" in text and '"city": "Berlin"' in text

    for evt in _notices(entry):
        notice = _format_async_delegation(evt)
        assert notice.count(NOTE) == 1 and "use metric units" in notice and '"city": "Berlin"' in notice


@pytest.mark.parametrize("opt_out", [False, True])
def test_missed_steer_is_redacted_on_every_path(opt_out, hooks, monkeypatch):
    """Parent copies honour security.redact_secrets; memory and plugin hooks are always forced."""
    if opt_out:
        monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    entry, complete, parent = _run(f"use key {SECRET}", "finalizer")

    assert complete["missed_steer"] == entry["missed_steer"]
    parent_copies = [entry["missed_steer"], complete["preview"], complete["summary"]]
    parent_copies += [_format_async_delegation(evt) for evt in _notices(entry)]
    for text in parent_copies:
        assert NOTE in text or text == entry["missed_steer"]
        assert (SECRET in text) is opt_out
    memory = parent._memory_manager.on_delegation.call_args.kwargs["result"]
    stop = next(c.kwargs for c in hooks.call_args_list if c.args[0] == "subagent_stop")["child_summary"]
    for text in (memory, stop):
        assert NOTE in text and "use key" in text and SECRET not in text
    for evt in _notices(entry):  # the durable row is always forced
        durable = json.dumps(redact_completion_event(evt))
        assert "use key" in durable and SECRET not in durable


def test_review_text_names_the_missed_steer_beyond_the_cap():
    from agent.review_engine import _extract_review_text
    text = _extract_review_text({"results": [{"status": "completed", "summary": "x" * 9000,
                                              "missed_steer": "check auth"}]}, cap=400)
    assert len(text) <= 400 and text.count(NOTE) == 1 and text.endswith("check auth]")


def test_failure_event_carries_the_typed_missed_steer_and_its_line_keeps_the_error():
    """``finish_failed`` (every failure path) relays the steer typed beside the note-carrying text, so the
    CLI tree echo / gateway notice line shows the real error and the note once."""
    events = []
    run = SimpleNamespace(child_progress_cb=lambda event, **kw: events.append((event, kw)), attach_worktree=lambda e: e)
    entry = _ChildRun.finish_failed(run, {"status": "failed", "duration_seconds": 3}, "check auth", preview="boom")
    (name, complete), = events
    assert name == "subagent.complete" and entry["missed_steer"] == complete["missed_steer"] == "check auth"
    line = format_subagent_complete_failure("g", complete["preview"], complete)
    assert ": boom." in line and line.count(NOTE) == 1 and line.endswith("check auth]")
