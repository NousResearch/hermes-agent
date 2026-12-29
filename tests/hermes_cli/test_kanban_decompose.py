"""Tests for the decomposer module + `hermes kanban decompose` CLI surface.

The auxiliary LLM client is mocked — no network calls. Tests exercise the
prompt plumbing, response parsing, DB writes (via the real DB helper),
and the assignee-fallback logic.
"""

from __future__ import annotations

import json as jsonlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_decompose as decomp


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_aux_response(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _mock_client_returning(content: str):
    client = MagicMock()
    client.chat.completions.create = MagicMock(return_value=_fake_aux_response(content))
    return client


def _patch_aux_client(content: str, *, model: str = "test-model"):
    # decompose_task now routes through call_llm (see #35566) — mock it at
    # the source module so task config, extra_body, and retries stay out of
    # unit-test scope.
    return patch(
        "agent.auxiliary_client.call_llm",
        return_value=_fake_aux_response(content),
    )


def _patch_list_profiles(names: list[str]):
    """Pretend the named profiles exist. The decomposer uses
    profiles_mod.list_profiles() to build the roster + valid-set, and
    profiles_mod.profile_exists() to resolve orchestrator/default."""
    from types import SimpleNamespace
    fake_profiles = [
        SimpleNamespace(
            name=n, is_default=(i == 0), description=f"desc for {n}",
            description_auto=False, model="m", provider="p", skill_count=1,
        )
        for i, n in enumerate(names)
    ]
    return [
        patch("hermes_cli.profiles.list_profiles", return_value=fake_profiles),
        patch("hermes_cli.profiles.profile_exists", side_effect=lambda x: x in names),
        patch("hermes_cli.profiles.get_active_profile_name", return_value=names[0] if names else "default"),
    ]


@pytest.mark.parametrize("reply", [
    '{"fanout": true, "tasks": [{"title": "research", "body": "look it up"}, {"title": "bui',
    '{fanout: true, tasks: [{"title": "research", "body": "x"}, {"title": "build", "body": "y"}]}',
    "{'fanout': true, 'tasks': [{\"title\": \"research\", \"body\": \"x\"}]}",
    '{ // plan\n"tasks": [{"title": "research", "body": "x"}, {"title": "build", "body": "y"}]}',
    '{{ "title": "research", "body": "x" }, {"title": "build", "body": "y"}}',
    'Tasks:\n[{"title": "research", "body": "x"}, {"title": "build", "body": "y"}]',
    '[{"title": "research", "body": "x"}, {"title": "bui',
    '{"title": "research", "body": "x"}\n{"title": "build", "body": "y"}',
    '{"title": "research", "body": "x"}, "tasks": [{"title": "build", "body": "y"}]}',
], ids=["cut_off", "bare_keys", "single_quotes", "comment", "double_brace", "array", "cut_off_array", "one_per_line", "closed_early"])
def test_reply_holding_several_tasks_is_never_read_as_its_first(kanban_home, reply):
    """When the whole reply is not one object, the objects inside it are only parts of the plan. Taking one
    would replace the card with its first subtask and drop the rest."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship a feature", triage=True)
    patches = _patch_list_profiles(["orchestrator", "researcher"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(reply):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()
    assert not outcome.ok and "malformed JSON" in outcome.reason
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
    assert (task.title, task.status) == ("ship a feature", "triage")


def test_decompose_with_fanout_creates_children(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship a feature", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "test split",
        "tasks": [
            {"title": "research", "body": "look it up", "assignee": "researcher", "parents": []},
            {"title": "build", "body": "code it", "assignee": "engineer", "parents": [0]},
        ],
    })

    patches = _patch_list_profiles(["orchestrator", "researcher", "engineer"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    assert outcome.fanout is True
    assert outcome.child_ids and len(outcome.child_ids) == 2

    with kbc.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, outcome.child_ids[0])
        c1 = kb.get_task(conn, outcome.child_ids[1])
    assert root.status == "todo"
    assert c0.status == "ready"
    assert c1.status == "todo"
    assert c0.assignee == "researcher"
    assert c1.assignee == "engineer"


def test_decompose_fanout_children_inherit_root_assignee_when_unrouted(kanban_home):
    """Unrouted children fall back to the ROOT task's assignee, not
    the decomposer's active profile (#114294). The active profile here is ``private``
    (an incognito profile with no credentials), so the old fallback spawned
    workers that deadlocked on capability blockers."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship it", assignee="zdr", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "test split",
        "tasks": [
            {"title": "research", "body": "look it up", "assignee": "made_up", "parents": []},
            {"title": "build", "body": "code it", "assignee": None, "parents": [0]},
        ],
    })

    # get_active_profile_name() is mocked to names[0] = "private" — the
    # global default chain would resolve there without kanban.default_assignee.
    patches = _patch_list_profiles(["private", "zdr"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), patch(
            "hermes_cli.config.load_config_readonly",
            return_value={},
        ):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, outcome.child_ids[0])
        c1 = kb.get_task(conn, outcome.child_ids[1])
    assert c0.assignee == "zdr"
    assert c1.assignee == "zdr"
    # Same class for the root: no ``orchestrator_profile`` must not hand the
    # orchestration card to the dispatcher's own (here: incognito) profile.
    assert root.assignee == "zdr"


def test_decompose_explicit_default_assignee_wins_over_root_assignee(kanban_home):
    """An explicitly configured ``kanban.default_assignee`` stays
    authoritative for unroutable children; the root task's assignee only
    fills in when no explicit default is set (explicit config → card
    assignee → active profile)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship it", assignee="engineer", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "test split",
        "tasks": [
            {"title": "research", "body": "look it up", "assignee": "made_up", "parents": []},
            {"title": "build", "body": "code it", "assignee": None, "parents": [0]},
        ],
    })

    patches = _patch_list_profiles(["engineer", "docs", "private"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"kanban": {"default_assignee": "docs"}},
        ):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        c0 = kb.get_task(conn, outcome.child_ids[0])
        c1 = kb.get_task(conn, outcome.child_ids[1])
    assert c0.assignee == "docs"
    assert c1.assignee == "docs"


def test_decompose_fanout_false_invalid_llm_assignee_uses_default(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="route me safely", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": False,
        "rationale": "single unit",
        "title": "Tightened title",
        "body": "Route to fallback.",
        "assignee": "made_up",
    })

    patches = _patch_list_profiles(["orchestrator", "fallback"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"kanban": {"default_assignee": "fallback"}},
        ):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
    assert task is not None
    assert task.assignee == "fallback"


def test_load_routing_falls_back_to_defaults_when_config_unreadable(kanban_home, monkeypatch):
    """decompose_task promises ok=False on expected failures; a config read that raises (missing
    profile home, HomeInitializationError) must not escape _load_routing as an exception."""
    from hermes_cli import config as config_mod

    def _boom():
        raise FileNotFoundError("profile home is gone")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    routing = decomp._load_routing()
    assert routing.default_assignee == "default" and routing.auto_promote is True


def test_decompose_returns_false_when_task_not_triage(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="x")  # ready, not triage

    patches = _patch_list_profiles(["orchestrator"])
    for p in patches:
        p.start()
    try:
        outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()
    assert outcome.ok is False




@pytest.mark.parametrize("count", [decomp._MAX_FANOUT_CHILDREN + 1, 500])
def test_decompose_fanout_over_cap_rejected(kanban_home, count):
    """A model (or steered task body) emitting >_MAX_FANOUT_CHILDREN tasks must not
    create that many real children — the 'use 2-6' prompt line is advisory only."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="big job", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "explode the board",
        "tasks": [{"title": f"t{i}", "body": "x", "parents": []}
                  for i in range(count)],
    })

    patches = _patch_list_profiles(["orchestrator"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert not outcome.ok
    assert "cap" in outcome.reason
    with kbc.connect() as conn:
        tasks = kb.list_tasks(conn)
        root = kb.get_task(conn, tid)
    assert [t.id for t in tasks] == [tid]  # no child rows written
    assert root.status == "triage"  # untouched — no children, no promotion


def test_clean_children_cap_boundary(kanban_home):
    routing = decomp._Routing(
        orchestrator="orchestrator", default_assignee="orchestrator",
        roster=[], valid_names={"orchestrator"}, auto_promote=True)
    ok_tasks = [{"title": f"t{i}", "body": "", "parents": []}
                for i in range(decomp._MAX_FANOUT_CHILDREN)]
    children, reason = decomp._clean_children("t1", ok_tasks, routing)
    assert reason == "" and len(children) == decomp._MAX_FANOUT_CHILDREN

    children, reason = decomp._clean_children(
        "t1", ok_tasks + [{"title": "one too many", "body": "", "parents": []}], routing)
    assert children == [] and "cap" in reason


def test_db_boundary_rejects_over_cap_fanout(kanban_home):
    """decompose_triage_task enforces the cap itself so no caller can bypass it."""
    from hermes_cli.kanban_db_graph import MAX_DECOMPOSE_CHILDREN, decompose_triage_task

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="big job", triage=True)
        children = [{"title": f"t{i}", "body": "", "parents": []}
                    for i in range(MAX_DECOMPOSE_CHILDREN + 1)]
        with pytest.raises(ValueError, match="cap"):
            decompose_triage_task(conn, tid, root_assignee=None, children=children, author="me")
        # atomic: nothing written
        tasks = kb.list_tasks(conn)
        root = kb.get_task(conn, tid)
    assert [t.id for t in tasks] == [tid]
    assert root.status == "triage"
