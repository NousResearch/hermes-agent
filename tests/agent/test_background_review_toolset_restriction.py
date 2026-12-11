"""Tests that the background review agent restricts tools at runtime, not at schema time.

Regression coverage for issue #15204 (the background skill-review agent must
not perform non-skill side effects like terminal, send_message, delegate_task)
combined with issue #25322 / PR #17276 (the review fork must hit the parent's
Anthropic/OpenRouter prefix cache).

Reconciling the two: the fork now inherits the parent's full ``tools`` schema
so the cache-key matches, and enforces the memory+skills restriction at
runtime via a thread-local whitelist on the existing
``get_pre_tool_call_block_message`` gate. Safety is preserved mechanically
(any non-whitelisted dispatch is blocked) without the schema-level narrowing
that caused the prefix-cache miss.
"""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import patch


def _make_agent_stub(agent_cls):
    """Create a minimal AIAgent-like object with just enough state for _spawn_background_review."""
    agent = object.__new__(agent_cls)
    agent.model = "test-model"
    agent.platform = "test"
    agent.provider = "openai"
    agent.session_id = "sess-123"
    agent.quiet_mode = True
    agent._memory_store = None
    agent._memory_enabled = True
    agent._user_profile_enabled = False
    agent._memory_nudge_interval = 5
    agent._skill_nudge_interval = 5
    agent.background_review_callback = None
    agent.status_callback = None
    agent._cached_system_prompt = None
    import datetime as _dt
    agent.session_start = _dt.datetime(2026, 1, 1, 12, 0, 0)
    agent._MEMORY_REVIEW_PROMPT = "review memory"
    agent._SKILL_REVIEW_PROMPT = "review skills"
    agent._COMBINED_REVIEW_PROMPT = "review both"
    # Non-None so the test catches a missing-kwarg regression.
    agent.enabled_toolsets = ["memory", "skills", "terminal"]
    agent.disabled_toolsets = ["spotify", "feishu_doc"]
    return agent


class _SyncThread:
    """Drop-in replacement for threading.Thread that runs the target inline."""

    def __init__(self, *, target=None, daemon=None, name=None):
        self._target = target

    def start(self):
        if self._target:
            self._target()


def test_background_review_matches_parent_toolset_config():
    """Fork must receive parent's toolset config so ``tools[]`` cache key matches."""
    import run_agent

    agent = _make_agent_stub(run_agent.AIAgent)
    captured = {}

    def _capture_init(self, *args, **kwargs):
        captured["enabled_toolsets"] = kwargs.get("enabled_toolsets", "UNSET")
        captured["disabled_toolsets"] = kwargs.get("disabled_toolsets", "UNSET")
        raise RuntimeError("stop after capturing init args")

    with patch.object(run_agent.AIAgent, "__init__", _capture_init), \
         patch("threading.Thread", _SyncThread):
        agent._spawn_background_review(
            messages_snapshot=[],
            review_memory=True,
            review_skills=False,
        )

    assert "enabled_toolsets" in captured, "AIAgent.__init__ was not called"
    assert captured["enabled_toolsets"] == agent.enabled_toolsets, (
        f"enabled_toolsets mismatch: {captured['enabled_toolsets']!r} "
        f"vs expected {agent.enabled_toolsets!r}"
    )
    assert captured["disabled_toolsets"] == agent.disabled_toolsets, (
        f"disabled_toolsets mismatch: {captured['disabled_toolsets']!r} "
        f"vs expected {agent.disabled_toolsets!r}"
    )


def test_background_review_installs_thread_local_whitelist():
    """The review fork must install a memory/skills-only thread-local whitelist.

    The schema-level toolset narrowing was lifted (for prefix-cache parity),
    so #15204's safety contract now relies on the runtime whitelist gate to
    deny terminal/send_message/delegate_task at dispatch time. Verify the
    whitelist is set with exactly the memory+skills tool names.
    """
    import run_agent
    from hermes_cli import plugins as _plugins

    captured = {}

    def _capture_whitelist(whitelist, deny_msg_fmt=None):
        captured["whitelist"] = set(whitelist)
        captured["deny_msg_fmt"] = deny_msg_fmt
        # Stop here — we just want to see what gets installed.
        raise RuntimeError("stop after capturing whitelist")

    agent = _make_agent_stub(run_agent.AIAgent)

    def _no_init(self, *args, **kwargs):
        # Don't crash AIAgent.__init__; let execution flow reach
        # set_thread_tool_whitelist.
        return None

    with patch.object(run_agent.AIAgent, "__init__", _no_init), \
         patch.object(_plugins, "set_thread_tool_whitelist", _capture_whitelist), \
         patch("threading.Thread", _SyncThread):
        agent._spawn_background_review(
            messages_snapshot=[],
            review_memory=True,
            review_skills=False,
        )

    assert "whitelist" in captured, "set_thread_tool_whitelist was not called"
    whitelist = captured["whitelist"]
    # memory + skills tools must be allowed
    assert "memory" in whitelist
    assert "skill_manage" not in whitelist
    assert "skill_view" in whitelist
    assert "skills_list" in whitelist
    # read-only file tools are allowed too (#61521): the model reaches for
    # read_file to inspect a skill before patching; denying it caused a
    # per-review denial storm that starved the self-improvement loop.
    assert "read_file" in whitelist
    assert "search_files" in whitelist
    # write/dangerous tools must NOT be in the whitelist
    assert "write_file" not in whitelist
    assert "patch" not in whitelist
    assert "terminal" not in whitelist
    assert "send_message" not in whitelist
    assert "delegate_task" not in whitelist
    assert "web_search" not in whitelist
    assert "execute_code" not in whitelist
    # The deny message must name the correct substitutes so a single denial
    # redirects the model instead of a 142-denial storm (#61521).
    deny = captured.get("deny_msg_fmt") or ""
    assert "skill_manage" not in deny
    assert "skill_view" in deny


def test_capture_and_curator_rewrite_require_complete_dispositions(tmp_path, monkeypatch):
    from agent import curator
    from agent.background_review import spawn_background_review_thread
    from hermes_cli import plugins
    import run_agent
    from tools import skill_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    skill_dir = tmp_path / "skills" / "reporting"
    skill_dir.mkdir(parents=True)
    skill = skill_dir / "SKILL.md"
    prefix = "---\nname: reporting\ndescription: Prepare local reports.\n---\n\n"
    trigger = "## When to Use\nUse for local reporting."
    old_rule = "Read the input before formatting the report."
    old = prefix + trigger + "\n\n" + old_rule + "\n"
    skill.write_text(old, encoding="utf-8")
    skill_usage.mark_agent_created("reporting")

    quote = "The report should use the verified counts."
    lesson = "Check counts against the source before preparing a report."

    def capture(self, **kwargs):
        directive, _message = plugins.get_pre_tool_call_directive("skill_manage", {})
        assert directive == "block"
        return {"final_response": json.dumps({
            "observation": {"skill": "reporting", "lesson": lesson, "quote": quote},
        })}

    agent = _make_agent_stub(run_agent.AIAgent)
    inbox = tmp_path / ".curator_revisions" / "inbox.json"
    reports = []
    dispositions = [
        {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve the trigger."},
        {"id": "R2", "action": "moved", "target": "references/format.md", "reason": "Preserve formatting detail."},
    ]
    revised = trigger + "\n\n" + lesson + " See references/format.md."

    def model(prompt, *, read_only):
        assert read_only
        if prompt.startswith("Validate evidence for proposed skill rules"):
            data = json.loads(prompt.split("\n\n", 1)[1])
            return {"final": json.dumps({"rules": [
                {"id": rule_id, "prior_rules": [], "observations": [o["id"] for o in data["observations"]]}
                for rule_id in data["proposed_rules"]
            ]})}
        if prompt.startswith("Check the proposed skill"):
            data = json.loads(prompt.split("\n\n", 1)[1])
            return {"final": json.dumps({"checked_files": list(data["proposed"]), "conflicts": []})}
        if prompt.startswith("Draft regression cases"):
            return {"final": json.dumps({"cases": [
                {"id": "report", "kind": "trigger", "scenario": "Prepare a local report.",
                 "options": {}, "expected": True},
                {"id": "outside", "kind": "trigger", "scenario": "Format a public flyer.",
                 "options": {}, "expected": False},
                {"id": "read-input", "kind": "behavior", "scenario": "What happens before formatting?",
                 "options": {"A": "Read the inputs.", "B": "Discard the inputs."}, "expected": "A"},
            ]})}
        if prompt.startswith("Run simulated skill regression"):
            return {"final": json.dumps({"answers": {"report": True, "outside": False, "read-input": "A"}})}
        assert old_rule in prompt and lesson in prompt
        reports.append(prompt)
        payload = {
            "body": revised, "references": {"references/format.md": old_rule},
            "dispositions": dispositions[:1] if len(reports) == 1 else dispositions,
        }
        return {"final": json.dumps(payload)}

    monkeypatch.setattr(curator, "_run_llm_review", model)
    with patch.object(run_agent.AIAgent, "__init__", lambda self, **kw: None), \
         patch.object(run_agent.AIAgent, "run_conversation", capture):
        for index in range(4):
            agent.session_id = f"report-session-{index}"
            target, _prompt = spawn_background_review_thread(
                agent, [{"role": "user", "content": quote}], review_skills=True)
            target()
            assert skill.read_text(encoding="utf-8") == old
            if index == 2:
                rows = json.loads(inbox.read_text(encoding="utf-8"))["observations"]
                assert {row["session"] for row in rows} == {f"report-session-{i}" for i in range(3)}
                assert quote not in inbox.read_text(encoding="utf-8")
                assert all(len(row["evidence_sha256"]) == 64 and row["date"] for row in rows)
                curator.save_state({"last_run_at": (datetime.now(UTC) - timedelta(hours=2)).isoformat()})
                assert curator.should_run_now()
                curator.run_curator_review(synchronous=True, consolidate=False)
                assert skill.read_text(encoding="utf-8") == old
                assert not (skill_dir / "references" / "format.md").exists()
                assert "incomplete dispositions" in curator.load_state()["last_run_summary"]
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert skill.read_text(encoding="utf-8") == prefix + revised + "\n"
    assert (skill_dir / "references" / "format.md").read_text(encoding="utf-8") == old_rule
    assert not json.loads(inbox.read_text(encoding="utf-8"))["observations"]
    (audit,) = (inbox.parent / "history").glob("*.json")
    record = json.loads(audit.read_text(encoding="utf-8"))
    assert record["status"] == "applied"
    assert record["before"] == old
    assert record["dispositions"][0] == dispositions[0] | {"status": "active", "replacement_ids": ["R1"]}
    assert record["dispositions"][1] == dispositions[1] | {"status": "active", "replacement_ids": ["R2"]}


def test_curator_discards_a_rewrite_when_the_skill_changes_during_review(tmp_path, monkeypatch):
    from agent import curator
    from tools import skill_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    skill = tmp_path / "skills" / "reporting" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    prefix = "---\nname: reporting\ndescription: Prepare local reports.\n---\n\n"
    trigger = "## When to Use\nUse for local reporting."
    original = prefix + trigger + "\n\nWe ran it on 2026-12-10.\n"
    skill.write_text(original, encoding="utf-8")
    skill_usage.mark_agent_created("reporting")
    concurrent = original + "\nValidate the source of every count.\n"

    def model(prompt, *, read_only):
        assert read_only
        assert "We ran it on 2026-12-10." in prompt
        skill.write_text(concurrent, encoding="utf-8")
        return {"final": json.dumps({
            "body": trigger,
            "references": {},
            "dispositions": [
                {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve the trigger."},
                {"id": "R2", "action": "dropped", "target": None, "reason": "Remove old run state."},
            ],
        })}

    monkeypatch.setattr(curator, "_run_llm_review", model)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert skill.read_text(encoding="utf-8") == concurrent
    assert "skill changed while the revision was being reviewed" in curator.load_state()["last_run_summary"]
    assert not list((tmp_path / ".curator_revisions" / "history").glob("*.json"))


def test_curator_churn_candidate_uses_growth_and_patch_counts(tmp_path, monkeypatch):
    from agent.curator_revision import select_candidate
    from tools import skill_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill = tmp_path / "skills" / "reporting" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    content = (
        "---\nname: reporting\ndescription: Prepare local reports.\n---\n\n"
        "## When to Use\nUse for local reporting.\n"
    )
    skill.write_text(content, encoding="utf-8")
    skill_usage.mark_agent_created("reporting")
    assert select_candidate(skill_usage.curated_report(), seed=True) is None

    skill.write_text(content + "\nCheck the counts against the source.\n", encoding="utf-8")
    grown = select_candidate(skill_usage.curated_report())
    assert grown is not None and grown.name == "reporting"

    skill.write_text(content, encoding="utf-8")
    for _ in range(9):
        skill_usage.bump_patch("reporting")
    assert select_candidate(skill_usage.curated_report()) is None
    skill_usage.bump_patch("reporting")
    patched = select_candidate(skill_usage.curated_report())
    assert patched is not None and patched.name == "reporting"


def test_read_file_registers_background_review_read_mark(tmp_path):
    """read_file inside a review fork must satisfy the read-before-write guard.

    The whitelist now allows read_file; without this mark, the model would
    read SKILL.md via read_file and still get "content has not been loaded
    in this review turn" on the follow-up skill_manage patch (#61521).
    """
    from tools.builtin.files.tool import read_file_tool
    from tools.skill_manager_guards import (
        _background_review_has_read,
        _reset_background_review_read_marks,
    )
    from tools.skill_provenance import (
        BACKGROUND_REVIEW,
        reset_current_write_origin,
        set_current_write_origin,
    )

    target = tmp_path / "SKILL.md"
    target.write_text("---\nname: t\n---\nbody\n")

    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        _reset_background_review_read_marks()
        assert not _background_review_has_read(target)
        out = read_file_tool(str(target), task_id="bg-review-test")
        assert "body" in out
        assert _background_review_has_read(target), (
            "full read_file inside a review fork must register with the "
            "read-before-write guard"
        )

        # A partial read must NOT satisfy the guard.
        _reset_background_review_read_marks()
        read_file_tool(str(target), offset=2, task_id="bg-review-test2")
        assert not _background_review_has_read(target)
    finally:
        reset_current_write_origin(token)


def test_read_file_outside_review_does_not_mark(tmp_path):
    """Foreground reads must not populate the review-fork read set."""
    from tools.builtin.files.tool import read_file_tool
    from tools.skill_manager_guards import (
        _background_review_has_read,
        _reset_background_review_read_marks,
    )

    target = tmp_path / "SKILL.md"
    target.write_text("content\n")
    _reset_background_review_read_marks()
    read_file_tool(str(target), task_id="fg-test")
    assert not _background_review_has_read(target)


def test_background_review_whitelist_includes_configured_extra_tools(
    tmp_path, monkeypatch
):
    """A profile may opt a specific proposal tool into background review.

    The review fork inherits the parent's full tool schema for cache parity,
    but runtime dispatch remains denied unless the tool is also present in the
    thread-local whitelist.  This config hook lets profiles grant a narrowly
    scoped, human-gated proposal tool without enabling unrelated side effects.
    """
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        "auxiliary:\n"
        "  background_review:\n"
        "    extra_tools:\n"
        "      - propose_shared_memory\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    import run_agent
    from hermes_cli import config as config_module
    from hermes_cli import plugins as _plugins

    config_module._LOAD_CONFIG_CACHE.clear()
    config_module._RAW_CONFIG_CACHE.clear()

    captured = {}

    def _capture_whitelist(whitelist, deny_msg_fmt=None):
        captured["whitelist"] = set(whitelist)

    def _capture_run_conversation(self, *, user_message, **kwargs):
        captured["review_prompt"] = user_message
        return {"final_response": "Nothing to save."}

    agent = _make_agent_stub(run_agent.AIAgent)

    def _no_init(self, *args, **kwargs):
        return None

    with patch.object(run_agent.AIAgent, "__init__", _no_init), \
         patch.object(
             run_agent.AIAgent,
             "run_conversation",
             _capture_run_conversation,
         ), \
         patch.object(run_agent.AIAgent, "shutdown_memory_provider", lambda self: None), \
         patch.object(run_agent.AIAgent, "close", lambda self: None), \
         patch.object(_plugins, "set_thread_tool_whitelist", _capture_whitelist), \
         patch("threading.Thread", _SyncThread):
        agent._spawn_background_review(
            messages_snapshot=[],
            review_memory=True,
            review_skills=False,
        )

    assert "propose_shared_memory" in captured["whitelist"]
    assert "terminal" not in captured["whitelist"]
    assert "propose_shared_memory" in captured["review_prompt"]


