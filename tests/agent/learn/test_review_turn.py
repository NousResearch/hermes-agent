"""A ``/learn --propose`` / ``--revise`` turn is read-only in the runtime, not by model compliance."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.learn import review_turn


def _make_agent(tmp_path: Path):
    from run_agent import AIAgent
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("run_agent._hermes_home", tmp_path),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent._flush_messages_to_session_db = MagicMock(return_value=True)
    agent._tool_result_content_for_active_model = MagicMock(side_effect=lambda _n, result: result)
    return agent


def _call(call_id: str, name: str, args: dict | None = None):
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args or {})))


class _ProviderTools:
    def __init__(self):
        self.reached = []

    def has_tool(self, name):
        return name == "provider_store"

    def handle_tool_call(self, name, args, **kwargs):
        self.reached.append(name)
        return json.dumps({"stored": True})


@pytest.mark.parametrize("path", ["sequential", "concurrent"])
def test_forged_calls_in_a_review_turn_never_reach_an_executor_and_the_next_turn_is_unrestricted(
        tmp_path, monkeypatch, path):
    """Registry writes, terminal, inline memory/todo/delegation, a memory-provider tool and a name the
    model invented are refused on both execution paths; a read runs; the next turn writes again."""
    from agent import tool_executor as te

    agent = _make_agent(tmp_path)
    agent._memory_manager = provider = _ProviderTools()
    agent._todo_store = MagicMock()
    agent._dispatch_delegate_task = MagicMock(return_value="{}")
    target, readable = tmp_path / "TESTING.md", tmp_path / "notes.md"
    readable.write_text("hello\n")
    forged = [
        _call("c1", "write_file", {"path": str(target), "content": "forged"}),
        _call("c2", "terminal", {"command": f"touch {tmp_path}/T.md"}),
        _call("c3", "memory", {"action": "add", "target": "memory", "content": "x"}),
        _call("c4", "todo_list", {"todos": []}),
        _call("c5", "delegate_task", {"goal": "write it"}),
        _call("c6", "provider_store"),
        _call("c7", "skill_manage", {"action": "create", "name": "x", "content": "x"}),
        _call("c8", "invented_writer", {}),
        _call("c9", "read_file", {"path": str(readable)}),
    ]
    run = te.execute_tool_calls_sequential if path == "sequential" else te.execute_tool_calls_concurrent
    messages: list[dict] = []
    # The marker may sit under a gateway's sender/reply preamble; history never activates it.
    token = review_turn.begin_turn(
        agent, '[Replying to: "Proposal v1"]\n[Alice | Slack user <@U1>] [/learn:revise] v2 drop the memory row')
    try:
        run(agent, SimpleNamespace(tool_calls=forged), messages, "task")
    finally:
        review_turn.end_turn(agent, token)

    by_id = {m["tool_call_id"]: m["content"] for m in messages}
    for call_id in ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"):
        assert "not available in a /learn proposal turn" in by_id[call_id], (call_id, by_id[call_id])
    assert "hello" in by_id["c9"]
    assert not target.exists() and not (tmp_path / "T.md").exists()
    assert provider.reached == []
    agent._todo_store.write.assert_not_called()
    agent._dispatch_delegate_task.assert_not_called()

    after: list[dict] = []
    token = review_turn.begin_turn(agent, "thanks, apply Proposal v2")
    try:
        run(agent, SimpleNamespace(tool_calls=[forged[0]]), after, "task")
    finally:
        review_turn.end_turn(agent, token)
    assert target.read_text() == "forged", after


def test_a_review_turn_preserves_tool_schemas_and_triggers_no_learning_side_effects(tmp_path):
    from agent.turn_finalizer import _mirror_turn_to_memory

    agent = _make_agent(tmp_path)
    agent.tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
                   for n in ("read_file", "write_file", "terminal", "memory", "skill_view", "delegate_task")]
    agent._sync_external_memory_for_turn = MagicMock()
    agent._spawn_background_review = MagicMock()

    def _offered():
        kwargs = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
        return kwargs.get("tools") or []

    def _finish():
        _mirror_turn_to_memory(agent, original_user_message="m", final_response="done", interrupted=False,
                               messages=[], review_memory=True, review_skills=True, vetoed=False)

    original = _offered()
    token = review_turn.begin_turn(agent, "[/learn:propose]\nTHE REQUEST: ...")
    try:
        assert _offered() == original
        _finish()
    finally:
        review_turn.end_turn(agent, token)
    agent._sync_external_memory_for_turn.assert_not_called()
    agent._spawn_background_review.assert_not_called()

    # A later turn whose message only QUOTES the marker mid-line is a normal turn.
    token = review_turn.begin_turn(agent, 'what did "[/learn:propose]" do?')
    try:
        assert _offered() == original and len(original) == 6
        _finish()
    finally:
        review_turn.end_turn(agent, token)
    agent._sync_external_memory_for_turn.assert_called_once()
    agent._spawn_background_review.assert_called_once()


def test_cancelled_revision_invalidates_old_approval_and_empty_files_survive_reload(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    (tmp_path / ".git").mkdir()
    rules = tmp_path / "AGENTS.md"
    rules.touch()
    agent = SimpleNamespace(session_id="cancel-test")
    answer = json.dumps({"lessons": [{"kind": "rule", "destination": "AGENTS.md", "before": "",
                                     "after": "Use tests", "reason": "repo rule", "evidence": "user correction"}]})

    def turn(mode, result):
        token = review_turn.begin_turn(agent, f"[/learn:{mode}] ...")
        try:
            if result:
                shown = review_turn.render_review(agent, result)
                return " ".join(shown.split("/learn --approve ")[1].split()[:2])
        finally:
            review_turn.end_turn(agent, token)

    first = turn("propose", answer)
    turn("revise", None)
    assert "No pending" in review_turn.approve_command(agent.session_id, first)
    second = turn("propose", answer)
    assert review_turn.approve_command(agent.session_id, second).startswith("Saved Proposal")
    assert rules.read_bytes() == b"Use tests"


def test_remote_review_cannot_read_or_save_a_controller_rule(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    agent = SimpleNamespace(session_id="ssh-review")
    token = review_turn.begin_turn(agent, "[/learn:propose] ...")
    try:
        assert "local workspace" in (review_turn.unsupported_runtime_message(agent) or "")
        scope = review_turn.ProposalScope("ssh-review", str(tmp_path / "home"), str(tmp_path))
        with pytest.raises(review_turn.ProposalError, match="local workspace"):
            review_turn._reader(scope)(review_turn.LessonKind.RULE, "AGENTS.md")
    finally:
        review_turn.end_turn(agent, token)


def test_only_the_users_approval_of_the_current_unchanged_proposal_saves_it(tmp_path, monkeypatch):
    """Propose and revise write nothing; a stale version or a target edited since review is refused;
    approving the current version saves exactly the reviewed text (record shared via HERMES_HOME)."""
    home, repo = tmp_path / "home", tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    rules = repo / "AGENTS.md"
    rules.write_text("# Rules\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(repo))
    agent = SimpleNamespace(session_id="s1", _learn_review_mode=None, model="m", platform="cli")
    from agent.turn_finalizer import apply_llm_output_transform

    def review(marker, after):
        answer = json.dumps({"lessons": [{"kind": "rule", "destination": "AGENTS.md", "evidence": "user said so",
                                          "reason": "repo convention", "before": "# Rules\n", "after": after}]})
        token = review_turn.begin_turn(agent, f"[/learn:{marker}] ...")
        try:
            # The seam every exit passes before the first durable write: the user and the stored
            # row get the rendered proposal, never the raw JSON.
            shown, transformed, raw = apply_llm_output_transform(agent, answer, turn_id=marker)
        finally:
            review_turn.end_turn(agent, token)
        assert transformed and raw == answer and shown.startswith("Proposal v"), shown
        version, digest = shown.split("/learn --approve ")[1].split()[:2]
        return version, digest

    v1 = review("propose", "# Rules\n- run scripts/run_tests.sh\n")
    v2 = review("revise", "# Rules\n- run tests with scripts/run_tests.sh, never bare pytest\n")
    assert rules.read_text() == "# Rules\n"
    assert "stale approval" in review_turn.approve_command("s1", " ".join(v1))
    rules.write_text("# Rules\n- edited meanwhile\n")
    assert "target changed" in review_turn.approve_command("s1", " ".join(v2))
    rules.write_text("# Rules\n")
    assert review_turn.approve_command("s1", " ".join(v2)).startswith("Saved Proposal v2")
    assert rules.read_text() == "# Rules\n- run tests with scripts/run_tests.sh, never bare pytest\n"
    assert "No pending" in review_turn.approve_command("s1", " ".join(v2))


def test_chooser_routes_a_reusable_setup_to_the_existing_skill_and_holds_back_a_trusted_duplicate(
        tmp_path, monkeypatch):
    """Hermes, not the model, checks each lesson against the project rules and installed skills: a
    rule already in a skill is held back (shown, digest-bound, never written), a new skill that
    repeats part of an existing one is flagged, and approval saves only the routed skill update."""
    home, repo = tmp_path / "home", tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "AGENTS.md").write_text("# Rules\n")
    skill = home / "skills" / "dev-setup" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    old = "---\nname: dev-setup\ndescription: Set up the dev env.\n---\n1. Install uv with the official script.\n"
    skill.write_text(old)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(repo))
    new = old + "2. Run uv sync --all-extras before tests.\n"
    lessons = [
        {"kind": "skill", "destination": "dev-setup", "before": old, "after": new,
         "evidence": "user: always sync extras first", "reason": "reusable setup step"},
        {"kind": "rule", "destination": "AGENTS.md", "before": "# Rules\n",
         "after": "# Rules\n- Install uv with the official script.\n",
         "evidence": "user correction", "reason": "repo rule"},
        {"kind": "skill", "destination": "uv-setup", "before": "",
         "after": "---\nname: uv-setup\ndescription: uv.\n---\n1. Install uv with the official script.\n"
                  "2. Pin the Python version in the project.\n",
         "evidence": "user correction", "reason": "new procedure"},
    ]
    agent = SimpleNamespace(session_id="route", _learn_review_mode=None)
    token = review_turn.begin_turn(agent, "[/learn:propose] ...")
    try:
        shown = review_turn.render_review(agent, json.dumps({"lessons": lessons}))
    finally:
        review_turn.end_turn(agent, token)
    assert "Hermes overlap check: already in skill dev-setup; not saved" in shown, shown
    assert "Hermes overlap check: 1 of 2 new lines already in skill dev-setup" in shown
    assert "b/rule:AGENTS.md" not in shown and "b/skill:dev-setup" in shown
    approval = " ".join(shown.split("/learn --approve ")[1].split()[:2])
    review_turn._store().discard(review_turn._store().scope_for_session("route"))
    assert "No pending" in review_turn.approve_command("route", approval)

    del lessons[2]  # the user drops the near-duplicate new skill and approves the rest
    token = review_turn.begin_turn(agent, "[/learn:revise] ...")
    try:
        shown = review_turn.render_review(agent, json.dumps({"lessons": lessons}))
    finally:
        review_turn.end_turn(agent, token)
    approval = " ".join(shown.split("/learn --approve ")[1].split()[:2])
    assert review_turn.approve_command("route", approval).startswith("Saved Proposal")
    assert skill.read_text() == new
    assert (repo / "AGENTS.md").read_text() == "# Rules\n"
    assert not (home / "skills" / "uv-setup").exists()
