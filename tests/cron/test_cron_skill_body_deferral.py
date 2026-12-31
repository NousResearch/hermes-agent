"""Scheduled prompts advertise a skill without embedding its body when the run can fetch it.

Cron skill bodies are deferred to ``skill_view`` only for a job that can call it and whose own
prompt names the task; skills-only jobs and jobs without ``skill_view`` keep the eager body.
"""

import json
from unittest.mock import patch

from cron.scheduler import _build_job_prompt


class TestBuildJobPromptSkillIndex:
    """Scheduled prompts advertise skills without embedding their full instructions."""

    def test_loaded_skill_body_is_deferred_to_skill_view(self):
        def _skill_view(name: str) -> str:
            return json.dumps({
                "success": True,
                "description": "A concise skill summary.",
                "content": "A very large skill body that must not enter the wake prompt.",
            })

        with patch("tools.skills_tool.skill_view", side_effect=_skill_view):
            result = _build_job_prompt({"skills": ["large-skill"], "prompt": "run"})

        assert "A concise skill summary." in result
        assert 'skill_view(name="large-skill")' in result
        assert "A very large skill body" not in result

    def test_deferred_skill_config_is_injected(self):
        def _skill_view(name: str) -> str:
            return json.dumps({
                "success": True,
                "description": "Uses configured data.",
                "metadata": {
                    "hermes": {
                        "config": [{
                            "key": "cron_config.data_dir",
                            "description": "Directory used by the cron skill",
                        }],
                    },
                },
                "content": "The full body stays deferred.",
            })

        with patch("tools.skills_tool.skill_view", side_effect=_skill_view), \
             patch("agent.skill_utils.resolve_skill_config_values",
                   return_value={"cron_config.data_dir": "/tmp/cron-data"}):
            result = _build_job_prompt({"skills": ["cron-config"], "prompt": "run"})

        assert "[Skill config (from" in result
        assert "cron_config.data_dir = /tmp/cron-data" in result
        assert "The full body stays deferred." not in result


class TestBuildJobPromptSkillDeferral:
    """Skill bodies are only deferred when the scheduled run can load them itself."""

    def _stub_skill_view(self, skill_dir: str | None = None):
        def _skill_view(name: str) -> str:
            payload = {"success": True, "content": "FULL BODY MARKER"}
            if skill_dir is not None:
                payload["skill_dir"] = skill_dir
            return json.dumps(payload)
        return _skill_view

    def test_body_deferred_when_skill_view_is_selected(self):
        job = {"skills": ["s"], "prompt": "run", "enabled_toolsets": ["skills_tools", "web"]}
        from tools.toolsets import _select_tool_names
        from cron import scheduler as _s
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
        names = _select_tool_names(_s._resolve_cron_enabled_toolsets(job, cfg),
                                   _s._resolve_cron_disabled_toolsets(cfg), quiet_mode=True)
        assert "skill_view" in names

        with patch("tools.skills_tool.skill_view", side_effect=self._stub_skill_view()):
            result = _build_job_prompt(job)

        assert 'skill_view(name="s")' in result
        assert "FULL BODY MARKER" not in result
        # The deferral is only sound if the advertised call really returns the body.
        assert "FULL BODY MARKER" in json.loads(self._stub_skill_view()("s"))["content"]

    def test_zero_tool_job_keeps_eager_body(self):
        job = {"skills": ["s"], "prompt": "run", "enabled_toolsets": []}
        with patch("tools.skills_tool.skill_view", side_effect=self._stub_skill_view()):
            result = _build_job_prompt(job)
        assert "FULL BODY MARKER" in result
        assert "when needed" not in result
        assert "The user has invoked" in result

    def test_restricted_selection_without_skill_view_keeps_eager_body(self):
        job = {"skills": ["s"], "prompt": "run", "enabled_toolsets": ["web"]}
        with patch("tools.skills_tool.skill_view", side_effect=self._stub_skill_view()):
            result = _build_job_prompt(job)
        assert "FULL BODY MARKER" in result
        assert "when needed" not in result
        assert "The user has invoked" in result

    def test_skills_only_job_keeps_eager_body(self):
        """A prompt-less (or blank-prompt) job IS the skill: there is nothing to defer against."""
        for job in ({"skills": ["s"]}, {"skills": ["s"], "prompt": "   "}):
            with patch("tools.skills_tool.skill_view", side_effect=self._stub_skill_view()):
                result = _build_job_prompt(job)
            assert "FULL BODY MARKER" in result
            assert "when needed" not in result
            assert "The user has invoked" in result

    def test_skill_dir_kept_in_eager_path(self):
        with patch("tools.skills_tool.skill_view",
                   side_effect=self._stub_skill_view(skill_dir="/tmp/x/s")):
            result = _build_job_prompt({"skills": ["s"], "prompt": "run", "enabled_toolsets": []})
        assert "FULL BODY MARKER" in result
        assert "[Skill directory: /tmp/x/s]" in result


class TestBuildJobPromptAbsoluteSkillPath:
    """Cron jobs may store absolute skill paths; normalize before skill_view."""

    def test_absolute_skill_path_normalized_before_skill_view(self, tmp_path):
        skills_dir = tmp_path / "skills"
        skill_dir = skills_dir / "alpha-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("# Alpha\nDo alpha.")
        absolute_path = str(skill_dir)
        seen_names: list[str] = []

        def _skill_view(name: str) -> str:
            seen_names.append(name)
            if name == "alpha-skill":
                return json.dumps({"success": True, "description": "Run alpha tasks.", "content": "# Alpha\nDo alpha."})
            return json.dumps({"success": False, "error": f"Skill '{name}' not found."})

        with patch("tools.skills_tool.SKILLS_DIR", skills_dir), \
             patch("tools.skills_tool.skill_view", side_effect=_skill_view):
            result = _build_job_prompt({"skills": [absolute_path], "prompt": "go"})

        assert seen_names == ["alpha-skill"]
        assert "Run alpha tasks." in result
        assert 'skill_view(name="alpha-skill")' in result
        assert "Do alpha." not in result

