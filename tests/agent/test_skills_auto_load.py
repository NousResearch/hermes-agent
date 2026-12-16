"""skills.auto_load: pinned skills land in every new session's prompt, resolved once per agent."""

from __future__ import annotations

from unittest.mock import patch


def _write_skill(root, name, body):
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Test.\n---\n\n{body}\n")
    return skill_dir / "SKILL.md"


def _bare_agent(session_id="auto-load-test"):
    from run_agent import AIAgent

    agent = AIAgent.__new__(AIAgent)
    agent.valid_tool_names = {"skills_list", "skill_view", "skill_manage"}
    agent.model = "test-model"
    agent.provider = "test"
    agent.pass_session_id = False
    agent.skip_context_files = False
    agent._context_cwd_is_launch_artifact = True  # no project-context walk; keeps the build tmp-home only
    agent.load_soul_identity = False
    agent._memory_enabled = False
    agent._user_profile_enabled = False
    agent._memory_manager = None
    agent._memory_store = None
    agent.session_id = session_id
    agent.platform = "telegram"
    agent._tool_use_enforcement = False
    agent.ephemeral_system_prompt = None
    agent._cached_system_prompt = None
    agent._auto_load_skills_resolved = False
    agent._auto_load_skills_result = ("", [], [])
    return agent


class TestBuildAutoLoadPrompt:
    def test_loads_configured_skills_and_reports_missing(self, tmp_path):
        """Config AND skill lookup resolve under *home_override* (profile-scoped), not the ambient home."""
        from agent.skill_commands import build_auto_load_prompt

        home = tmp_path / "profile-home"
        _write_skill(home / "skills", "pinned-skill", "PINNED CONTENT")
        (home / "config.yaml").write_text(
            "skills:\n  auto_load: ['pinned-skill', ' pinned-skill ', 'no-such-skill', 7]\n", encoding="utf-8")
        prompt, loaded, missing = build_auto_load_prompt(task_id="s1", home_override=home)
        assert loaded == ["pinned-skill"]
        assert missing == ["no-such-skill"]
        assert "PINNED CONTENT" in prompt
        assert prompt.count("auto-loaded via config (skills.auto_load)") == 1

    def test_explicit_preload_dedupes_against_auto_loaded_names(self, tmp_path):
        from agent.skill_commands import build_preloaded_skills_prompt

        _write_skill(tmp_path, "pinned-skill", "PINNED CONTENT")
        _write_skill(tmp_path, "extra-skill", "EXTRA CONTENT")
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            prompt, loaded, missing = build_preloaded_skills_prompt(
                ["pinned-skill", "extra-skill"], task_id="s1", excluded_loaded_names={"pinned-skill"},
            )
        # Still counted as resolved (so a typo elsewhere degrades gracefully), but not rendered twice.
        assert loaded == ["pinned-skill", "extra-skill"] and missing == []
        assert "PINNED CONTENT" not in prompt and "EXTRA CONTENT" in prompt


class TestSharedPromptPath:
    def test_prompt_is_byte_stable_after_config_and_skill_mutation(self, tmp_path, monkeypatch):
        """The whole point: rebuilds (model switch, compression) reuse the first resolution."""
        monkeypatch.delenv("HERMES_IGNORE_RULES", raising=False)
        skill_file = _write_skill(tmp_path, "stable-skill", "ORIGINAL SKILL BYTES")
        cfg = {"skills": {"auto_load": ["stable-skill"]}}
        agent = _bare_agent()
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path), \
             patch("hermes_cli.config.load_config_readonly", return_value=cfg):
            first = agent._build_system_prompt()
            assert "ORIGINAL SKILL BYTES" in first and agent._auto_load_skills_result[1] == ["stable-skill"]
            skill_file.write_text("---\nname: stable-skill\ndescription: Test.\n---\n\nMUTATED BYTES\n")
            cfg["skills"]["auto_load"] = []
            agent.model = "after-switch"
            agent._cached_system_prompt = None
            rebuilt = agent._build_system_prompt()
        assert "ORIGINAL SKILL BYTES" in rebuilt and "MUTATED BYTES" not in rebuilt

    def test_gates_suppress_auto_load(self, tmp_path, monkeypatch):
        """HERMES_IGNORE_RULES, skip_context_files (delegate children / internal forks) and a session without
        the skills toolset all keep pinned skills out of the prompt."""
        _write_skill(tmp_path, "stable-skill", "ORIGINAL SKILL BYTES")
        cfg = {"skills": {"auto_load": ["stable-skill"]}}
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path), \
             patch("hermes_cli.config.load_config_readonly", return_value=cfg):
            monkeypatch.setenv("HERMES_IGNORE_RULES", "true")
            agent = _bare_agent()
            assert "ORIGINAL SKILL BYTES" not in agent._build_system_prompt()
            assert agent._auto_load_skills_resolved is True and agent._auto_load_skills_result == ("", [], [])

            monkeypatch.delenv("HERMES_IGNORE_RULES")
            child = _bare_agent("child")
            child.skip_context_files = True
            assert "ORIGINAL SKILL BYTES" not in child._build_system_prompt()
            no_skills = _bare_agent("no-skills")
            no_skills.valid_tool_names = {"memory"}
            assert "ORIGINAL SKILL BYTES" not in no_skills._build_system_prompt()
            assert "ORIGINAL SKILL BYTES" in _bare_agent("full")._build_system_prompt()


class TestMeetingSkillMarksSession:
    """A pinned meeting skill marks the session it is served to, in the real profile store (WORK-043)."""

    def _setup(self, tmp_path):
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope

        skills = tmp_path / "skills"
        _write_skill(skills, "meeting-action-items", "MEETING SKILL BYTES")
        _write_skill(skills, "other-skill", "OTHER SKILL BYTES")
        home = tmp_path / "home"
        home.mkdir()
        store = open_persistence(profile_scope(home=home))
        for sid in ("s1", "s2", "unrelated"):
            store.sessions.create(NewSession(session_id=sid, source="cli"))
        return skills, store

    def _agent(self, store, sid):
        agent = _bare_agent(sid)
        agent.persistence = None
        agent._session_db = store
        return agent

    def test_marks_served_session_and_each_rotation(self, tmp_path, monkeypatch):
        from agent.meeting_recall import is_meeting

        monkeypatch.delenv("HERMES_IGNORE_RULES", raising=False)
        skills, store = self._setup(tmp_path)
        cfg = {"skills": {"auto_load": ["meeting-action-items", "other-skill"]}}
        with patch("tools.skills_tool.SKILLS_DIR", skills), \
             patch("hermes_cli.config.load_config_readonly", return_value=cfg):
            agent = self._agent(store, "s1")
            first = agent._build_system_prompt()
            assert "MEETING SKILL BYTES" in first and "OTHER SKILL BYTES" in first
            assert is_meeting(store, "s1")
            # /new-style rotation: the cached blocks are re-served to a fresh session, which is marked first.
            agent.session_id = "s2"
            agent._cached_system_prompt = None
            assert agent._build_system_prompt() == first
            assert is_meeting(store, "s2")
            # Control: unrelated sessions and an agent pinning only an ordinary skill stay untagged.
            cfg["skills"]["auto_load"] = ["other-skill"]
            plain = self._agent(store, "unrelated")
            assert "OTHER SKILL BYTES" in plain._build_system_prompt()
        assert not is_meeting(store, "unrelated")

    def test_fresh_agent_creates_its_row_before_marking(self, tmp_path, monkeypatch):
        """An agent that creates its own session row lazily (after the first prompt build) still gets the
        pinned meeting skill: the row is created before the mark, and the first build is the cached one."""
        from agent.meeting_recall import is_meeting

        monkeypatch.delenv("HERMES_IGNORE_RULES", raising=False)
        skills, store = self._setup(tmp_path)
        cfg = {"skills": {"auto_load": ["meeting-action-items", "other-skill"]}}
        with patch("tools.skills_tool.SKILLS_DIR", skills), \
             patch("hermes_cli.config.load_config_readonly", return_value=cfg):
            agent = self._agent(store, "fresh")
            agent.persistence = store
            agent._persist_disabled = False
            agent._session_db_created = False
            agent._session_init_model_config = None
            agent._parent_session_id = None
            assert store.sessions.get("fresh") is None
            assert "MEETING SKILL BYTES" in agent._build_system_prompt()
        assert agent._session_db_created and store.sessions.get("fresh") is not None
        assert is_meeting(store, "fresh")

    def test_unmarkable_session_withholds_only_the_meeting_skill(self, tmp_path, monkeypatch):
        from agent.meeting_recall import is_meeting

        monkeypatch.delenv("HERMES_IGNORE_RULES", raising=False)
        skills, store = self._setup(tmp_path)
        cfg = {"skills": {"auto_load": ["meeting-action-items", "other-skill"]}}
        with patch("tools.skills_tool.SKILLS_DIR", skills), \
             patch("hermes_cli.config.load_config_readonly", return_value=cfg):
            for agent in (self._agent(store, "no-such-row"), self._agent(None, "s1")):
                prompt = agent._build_system_prompt()
                assert "MEETING SKILL BYTES" not in prompt and "OTHER SKILL BYTES" in prompt
            # The failure is not cached: once the session is markable the skill is served.
            agent = self._agent(store, "no-such-row")
            agent._build_system_prompt()
            agent.session_id = "s2"
            agent._cached_system_prompt = None
            assert "MEETING SKILL BYTES" in agent._build_system_prompt()
        assert not is_meeting(store, "s1") and is_meeting(store, "s2")
