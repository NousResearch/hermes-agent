"""Tests for agent/system_prompt.py — context-file cwd wiring."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from agent.system_prompt import build_system_prompt, build_system_prompt_parts


def _make_agent(**overrides):
    base = dict(
        load_soul_identity=False,
        skip_context_files=False,
        valid_tool_names=[],
        _task_completion_guidance=False,
        _tool_use_enforcement=False,
        _environment_probe=False,
        _kanban_worker_guidance="",
        _memory_store=None,
        _memory_manager=None,
        model="",
        provider="",
        platform="",
        pass_session_id=False,
        session_id="",
        # build_system_prompt drains pending truncation warnings and
        # forwards each to this; a warning left in the ContextVar by an
        # earlier test file (they share one thread's context under plain
        # pytest) must not make this stub AttributeError.
        _emit_status=lambda *_args, **_kwargs: None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _captured_context_cwd(agent):
    """The cwd build_system_prompt_parts hands to build_context_files_prompt."""
    captured = {}

    def fake_context_files(
        cwd=None, skip_soul=False, context_length=None,
        allow_install_tree_fallback=False, home_override=None,
    ):
        captured["cwd"] = cwd
        return ""

    with (
        patch("agent.prompt_builder.load_soul_md", return_value=""),
        patch("agent.prompt_builder.build_environment_hints", return_value=""),
        patch("agent.prompt_builder.build_context_files_prompt", side_effect=fake_context_files),
    ):
        build_system_prompt_parts(agent)
    return captured["cwd"]


@pytest.mark.parametrize("task_id, expected", [(None, False), ("t_worker", True)])
def test_kanban_guidance_requires_worker_task_at_agent_init(monkeypatch, task_id, expected):
    """A profile can expose kanban tools without making the session a worker."""
    from agent.agent_init import _load_tools
    from agent.prompt_builder import KANBAN_GUIDANCE
    from tools import schemas as tool_schemas

    if task_id is None:
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    else:
        monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    monkeypatch.setattr(
        tool_schemas,
        "get_tool_definitions",
        lambda **_kwargs: [{"function": {"name": "kanban_show"}}],
    )
    agent = SimpleNamespace(quiet_mode=True)

    _load_tools(agent, enabled_toolsets=["kanban"], disabled_toolsets=None)

    assert (agent._kanban_worker_guidance == KANBAN_GUIDANCE) is expected


@pytest.mark.parametrize("task_id, owner, expected", [
    (None, True, False),        # interactive session with the kanban toolset enabled
    ("t_worker", True, True),   # the dispatcher-owned worker
    ("t_worker", False, False), # cron run / delegate child inheriting the worker's env
])
def test_kanban_guidance_fallback_requires_owned_worker_task(monkeypatch, task_id, owner, expected):
    """Prompt fallback preserves the worker boundary when init was bypassed: tool access
    is not identity, and an inherited HERMES_KANBAN_TASK is not ownership (#112486)."""
    from contextlib import nullcontext

    from agent.delegation_context import non_dispatcher_owned_context
    from agent.prompt_builder import KANBAN_GUIDANCE
    from agent.system_prompt import _tool_guidance_block

    if task_id is None:
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    else:
        monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    agent = _make_agent(valid_tool_names={"kanban_show"})
    delattr(agent, "_kanban_worker_guidance")

    with nullcontext() if owner else non_dispatcher_owned_context():
        assert (_tool_guidance_block(agent) == KANBAN_GUIDANCE) is expected


@pytest.mark.parametrize("stores", [(True, True), (False, True), (True, False), (False, False)])
@pytest.mark.parametrize("names", [
    set(), {"memory"}, {"memory", "skill_view", "skills_list"},
    {"memory", "skill_view", "skills_list", "skill_manage"},
])
def test_memory_guidance_respects_available_writes(stores, names, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    agent = _make_agent(valid_tool_names=names, skip_context_files=True,
                        _memory_enabled=stores[0], _user_profile_enabled=stores[1])
    prompt = build_system_prompt(agent)
    enabled = "memory" in names and any(stores)
    assert ("Memory is the narrow exception" in prompt) == enabled
    assert ("(skill_manage)" in prompt) == (enabled and "skill_manage" in names)
    if enabled and not stores[0]:
        assert "never target='memory'" in prompt


class TestContextFileCwd:
    def test_none_when_terminal_cwd_unset(self, monkeypatch):
        # Unset → None, so discovery falls back to the launch dir inside
        # build_context_files_prompt (the local-CLI #19242 contract).
        monkeypatch.delenv("TERMINAL_CWD", raising=False)
        assert _captured_context_cwd(_make_agent()) is None

    def test_configured_dir_when_terminal_cwd_set(self, monkeypatch, tmp_path):
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        assert _captured_context_cwd(_make_agent()) == tmp_path

    def test_desktop_launch_artifact_does_not_load_bundled_agents_md(
        self, monkeypatch, tmp_path
    ):
        from agent import runtime_cwd

        monkeypatch.setattr(runtime_cwd, "_PACKAGE_ROOT", tmp_path.resolve())
        monkeypatch.chdir(tmp_path)
        (tmp_path / "AGENTS.md").write_text("bundled contributor instructions")

        agent = _make_agent(
            platform="desktop",
            _context_cwd_is_launch_artifact=True,
        )
        with (
            patch("agent.prompt_builder.load_soul_md", return_value=""),
            patch("agent.prompt_builder.build_environment_hints", return_value=""),
            patch("agent.system_prompt.resolve_context_cwd", return_value=None),
        ):
            context = build_system_prompt_parts(agent)["context"]

        assert "bundled contributor instructions" not in context

    def test_desktop_launch_artifact_uses_profile_configured_cwd(
        self, monkeypatch, tmp_path
    ):
        from agent import runtime_cwd

        launch = tmp_path / "launch"
        workspace = tmp_path / "workspace"
        launch.mkdir()
        workspace.mkdir()
        monkeypatch.setattr(runtime_cwd, "_PACKAGE_ROOT", launch.resolve())
        monkeypatch.chdir(launch)
        monkeypatch.setenv("TERMINAL_CWD", str(workspace))
        (launch / "AGENTS.md").write_text("bundled contributor instructions")
        (workspace / "AGENTS.md").write_text("operator workspace rules")

        token = runtime_cwd.set_session_cwd(str(launch))
        try:
            agent = _make_agent(
                platform="desktop",
                _context_cwd_is_launch_artifact=True,
            )
            with (
                patch("agent.prompt_builder.load_soul_md", return_value=""),
                patch("agent.prompt_builder.build_environment_hints", return_value=""),
            ):
                context = build_system_prompt_parts(agent)["context"]
        finally:
            runtime_cwd.reset_session_cwd(token)

        assert "operator workspace rules" in context
        assert "bundled contributor instructions" not in context

    def test_desktop_explicit_install_tree_workspace_still_loads_agents_md(
        self, monkeypatch, tmp_path
    ):
        from agent import runtime_cwd

        monkeypatch.setattr(runtime_cwd, "_PACKAGE_ROOT", tmp_path.resolve())
        monkeypatch.chdir(tmp_path)
        (tmp_path / "AGENTS.md").write_text("chosen workspace instructions")

        agent = _make_agent(
            platform="desktop",
            _context_cwd_is_launch_artifact=False,
        )
        with (
            patch("agent.prompt_builder.load_soul_md", return_value=""),
            patch("agent.prompt_builder.build_environment_hints", return_value=""),
            patch("agent.system_prompt.resolve_context_cwd", return_value=tmp_path),
        ):
            context = build_system_prompt_parts(agent)["context"]

        assert "chosen workspace instructions" in context


def _stable_prompt(agent):
    with (
        patch("agent.prompt_builder.load_soul_md", return_value=""),
        patch("agent.prompt_builder.build_environment_hints", return_value=""),
        patch("agent.prompt_builder.build_context_files_prompt", return_value=""),
    ):
        return build_system_prompt_parts(agent)["stable"]


def _prompt_parts(agent):
    with (
        patch("agent.prompt_builder.load_soul_md", return_value=""),
        patch("agent.prompt_builder.build_environment_hints", return_value=""),
        patch("agent.prompt_builder.build_context_files_prompt", return_value=""),
    ):
        return build_system_prompt_parts(agent)


class TestSteerChannelNote:
    """#82877: a cron agent is never reachable by a real steer, so teaching it the trusted marker only
    hands the model a format it can self-emit and then obey; interactive sessions keep the note."""

    def test_cron_session_is_not_taught_the_steer_marker(self, monkeypatch):
        from agent import system_prompt

        monkeypatch.setattr(system_prompt, "STEER_CHANNEL_NOTE", "STEER")
        stable = _stable_prompt(_make_agent(valid_tool_names=["read_file"], platform="cron"))
        assert "STEER" not in stable

    def test_interactive_and_subagent_sessions_keep_the_steer_marker(self, monkeypatch):
        from agent import system_prompt

        monkeypatch.setattr(system_prompt, "STEER_CHANNEL_NOTE", "STEER")
        for platform in ("telegram", "subagent", "cli"):
            stable = _stable_prompt(_make_agent(valid_tool_names=["read_file"], platform=platform))
            assert "STEER" in stable, platform


def _init_code_repo(path):
    """A git repo that actually holds code — the coding posture requires a source
    file (or manifest), not a bare ``.git`` (a prose/notes repo stays general)."""
    import subprocess

    subprocess.run(["git", "-C", str(path), "init", "-q"], check=True)
    (path / "main.py").write_text("print('hi')\n")


class TestCodingContextBlock:
    def test_injected_when_active(self, monkeypatch, tmp_path):
        _init_code_repo(tmp_path)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        agent = _make_agent(valid_tool_names=["read_file"], platform="cli")
        parts = _prompt_parts(agent)
        assert "coding agent" in parts["stable"]
        assert "Workspace" in parts["context"]

    def test_absent_when_off(self, monkeypatch, tmp_path):
        _init_code_repo(tmp_path)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        agent = _make_agent(valid_tool_names=["read_file"], platform="cli")
        # Drive the real path: force the resolved mode to "off" via config.
        with patch("agent.coding_context._coding_mode", return_value="off"):
            stable = _stable_prompt(agent)
        assert "coding agent" not in stable

    def test_absent_without_tools(self, monkeypatch, tmp_path):
        _init_code_repo(tmp_path)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        agent = _make_agent(valid_tool_names=[], platform="cli")
        assert "coding agent" not in _stable_prompt(agent)


def test_shared_project_context_precedes_worktree_bytes(monkeypatch, tmp_path):
    import os

    monkeypatch.setenv("TERMINAL_ENV", "local")
    prompts = []
    for name in ("worktree-a", "worktree-b"):
        cwd = tmp_path / name
        cwd.mkdir()
        (cwd / "AGENTS.md").write_text("Shared project instructions.")
        monkeypatch.setenv("TERMINAL_CWD", str(cwd))
        agent = _make_agent(platform="cli")
        parts = build_system_prompt_parts(agent)
        full = "\n\n".join(parts.values())
        assert full.index("Shared project instructions.") < full.index("Current working directory:")
        assert str(cwd) not in parts["stable"]
        assert full == "\n\n".join(build_system_prompt_parts(agent).values())
        prompts.append(full)
    common = os.path.commonprefix(prompts)
    assert "Shared project instructions." in common


def test_stored_prompt_cwd_ignores_project_host_decoys(monkeypatch, tmp_path):
    from agent.conversation_loop import _stored_prompt_matches_runtime

    cwd = tmp_path / "worktree"
    cwd.mkdir()
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(cwd))
    decoy = "# Hermes runtime environment\n\nHost: Example\nUser home directory: /example\nCurrent working directory: /example\n"
    (cwd / "AGENTS.md").write_text(decoy)
    monkeypatch.setenv("HERMES_ENVIRONMENT_HINT", decoy + "\nModel: decoy\nProvider: decoy\nPlatform: decoy")
    agent = _make_agent(
        platform="cli", model="test-model", provider="test-provider",
        _memory_enabled=True, _user_profile_enabled=False,
        _memory_store=SimpleNamespace(format_for_system_prompt=lambda _: decoy),
    )
    parts = build_system_prompt_parts(agent)
    full = "\n\n".join(parts.values())
    assert _stored_prompt_matches_runtime(agent, full)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    assert not _stored_prompt_matches_runtime(agent, full)
    # Previously persisted host-before-context prompts keep their original anchor.
    legacy = f"Host: Example\nUser home directory: {tmp_path}\nCurrent working directory: {cwd}\n\n# Project Context\n\n{decoy}\nModel: test-model\nProvider: test-provider\nPlatform: cli"
    assert not _stored_prompt_matches_runtime(agent, legacy)
    monkeypatch.setenv("TERMINAL_CWD", str(cwd))
    assert _stored_prompt_matches_runtime(agent, legacy)


def test_stored_prompt_stamped_for_another_session_is_not_restored(monkeypatch, tmp_path):
    """With the Session ID trailer on, a prompt persisted for another session (a /branch child
    copies its parent's bytes) must rebuild instead of telling the model the parent's id."""
    from agent.conversation_loop import _stored_prompt_matches_runtime

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    fields = dict(platform="cli", model="test-model", provider="test-provider", pass_session_id=True)
    parent_prompt = build_system_prompt(_make_agent(session_id="parent-sid", **fields))
    assert _stored_prompt_matches_runtime(_make_agent(session_id="parent-sid", **fields), parent_prompt)
    assert not _stored_prompt_matches_runtime(_make_agent(session_id="child-sid", **fields), parent_prompt)


class TestFollowThroughBlock:
    """One block steers how far a model carries work: attended text, a narrower unattended text, or none."""

    OLD = ("# Tool-use enforcement", "# Execution discipline")
    ATTENDED, UNATTENDED = "is a request to fix it", "Do not widen it"

    def _block(self, model, tool_use_enforcement="auto", execution_guidance="auto", *, valid_tool_names=("terminal",), **fields):
        stable = _stable_prompt(_make_agent(
            valid_tool_names=list(valid_tool_names), model=model,
            _tool_use_enforcement=tool_use_enforcement, _execution_guidance=execution_guidance, **fields))
        assert not any(old in stable for old in self.OLD)
        assert stable.count("# Following through") == (self.ATTENDED in stable) + (self.UNATTENDED in stable)
        return "attended" if self.ATTENDED in stable else "unattended" if self.UNATTENDED in stable else None

    def test_default_follows_the_model_and_whether_a_person_is_asking(self):
        for model in ("openai/gpt-6.3-astra", "google/gemini-4-hydrogen", "x-ai/grok-4.7", "moonshotai/kimi-k3", "mistral/large"):
            assert self._block(model) == "attended", model
            # Nobody is there to stop a repair: a saved check stays a check.
            for unattended in (dict(platform="cron"), dict(platform="subagent"), dict(platform="webhook"), dict(_delegate_depth=1)):
                assert self._block(model, **unattended) == "unattended", (model, unattended)
            # A person's client talks through api_server, and a detached fork replays its parent's prompt.
            for attended in (dict(platform="api_server"), dict(_persist_disabled=True)):
                assert self._block(model, **attended) == "attended", (model, attended)
        assert self._block("anthropic/claude-opus-5.6") == "attended"
        assert self._block("anthropic/claude-opus-5.6", platform="cron") is None
        assert self._block("nvidia/nemotron-3.5-super-vl") is None
        assert self._block("openai/gpt-6.3-astra", valid_tool_names=()) is None

    def test_gpt_is_told_to_answer_fully_and_send_updates_only_where_a_person_reads_them(self):
        from agent.model_guidance.follow_through import GPT_REPLY_GUIDANCE

        def told(model, **fields):
            fields = {"valid_tool_names": ["terminal"], "_tool_use_enforcement": "auto", **fields}
            return GPT_REPLY_GUIDANCE in _stable_prompt(_make_agent(model=model, **fields))

        gpt = "openai/gpt-6.3-astra"
        assert told(gpt) and told(gpt, platform="telegram")
        assert not any(told(gpt, **off) for off in (
            {"platform": "cron"}, {"platform": "subagent"}, {"valid_tool_names": []}, {"_tool_use_enforcement": False},
            {"platform": "api_server"}, {"platform": "curator"}, {"platform": "homeassistant"}, {"_oneshot_session": True}))
        assert not told("anthropic/claude-opus-5.6") and not told("google/gemini-4-hydrogen")

    def test_non_gpt_models_get_interim_preamble_only_where_interim_text_reaches_a_person(self, tmp_path):
        import yaml
        from agent.model_guidance.follow_through import GPT_BATCH_GUIDANCE, GPT_REPLY_GUIDANCE, INTERIM_PREAMBLE_GUIDANCE
        from agent.runtime_scope import bind_profile_scope
        from hermes_cli.plugins import discover_plugins

        home = tmp_path / "home"
        home.mkdir()
        cfg_file = home / "config.yaml"

        def write_cfg(data):
            cfg_file.write_text("" if not data else yaml.safe_dump(data), encoding="utf-8")

        def prompt_for(model, **fields):
            fields = {"valid_tool_names": ["terminal"], "_tool_use_enforcement": "auto", **fields}
            return _stable_prompt(_make_agent(model=model, **fields))

        with bind_profile_scope(home):
            discover_plugins()
            write_cfg({})

            # GPT with a callback set gets GPT_REPLY_GUIDANCE only — never duplicate progress instructions.
            gpt_prompt = prompt_for("openai/gpt-6.3-astra", platform="telegram", interim_assistant_callback=lambda *_a: None)
            assert GPT_REPLY_GUIDANCE in gpt_prompt and INTERIM_PREAMBLE_GUIDANCE not in gpt_prompt

            # GPT keeps main's gate untouched (including GPT_BATCH_GUIDANCE) on low-tier, Mattermost, and interim=false.
            for plat, disp in (
                ("signal", {}),
                ("email", {}),
                ("mattermost", {}),
                ("telegram", {"interim_assistant_messages": False}),
            ):
                write_cfg({"display": disp} if disp else {})
                gp = prompt_for("openai/gpt-6.3-astra", platform=plat, valid_tool_names=["terminal", "execute_code"])
                assert GPT_REPLY_GUIDANCE in gp and GPT_BATCH_GUIDANCE in gp and INTERIM_PREAMBLE_GUIDANCE not in gp, (plat, disp)
            write_cfg({})

            # Claude and Gemini on Telegram, CLI, local, and Desktop get the short preamble (and not GPT's block).
            for model in ("anthropic/claude-opus-5.6", "google/gemini-4-hydrogen"):
                for plat in (None, "local", "cli", "desktop", "telegram"):
                    p = prompt_for(model, platform=plat)
                    assert INTERIM_PREAMBLE_GUIDANCE in p and GPT_REPLY_GUIDANCE not in p, (model, plat)

            # Excluded platforms, unattended runs, one-shots, no tools, disabled follow-through, and non-follow-through models get none.
            claude = "anthropic/claude-opus-5.6"
            for off in (
                {"platform": "api_server"}, {"platform": "curator"}, {"platform": "batch"},
                {"platform": "homeassistant"}, {"platform": "raft"}, {"platform": "a2a"},
                {"platform": "cron"}, {"platform": "subagent"}, {"platform": "webhook"},
                {"_delegate_depth": 1}, {"_oneshot_session": True},
                {"valid_tool_names": []}, {"_tool_use_enforcement": False},
            ):
                assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, **off), off
            for non_ft_model in ("nousresearch/hermes-4-405b", "nvidia/nemotron-3.5-super-vl"):
                assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(non_ft_model, platform="telegram"), non_ft_model

            # Stock empty config.yaml with real platform registry: all 5 low/minimal platforms default interim OFF.
            for low_plat in ("signal", "email", "whatsapp_cloud", "bluebubbles", "photon"):
                assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, platform=low_plat), low_plat
            write_cfg({"display": {"platforms": {"signal": {"interim_assistant_messages": True}}}})
            assert INTERIM_PREAMBLE_GUIDANCE in prompt_for(claude, platform="signal")
            write_cfg({})

            # Mattermost requires an explicit per-platform opt-in even when global interim is True (or platform is null).
            assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, platform="mattermost")
            write_cfg({"display": {"interim_assistant_messages": True}})
            assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, platform="mattermost")
            write_cfg({"display": {"platforms": {"mattermost": {"interim_assistant_messages": None}}}})
            assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, platform="mattermost")
            write_cfg({"display": {"platforms": {"mattermost": {"interim_assistant_messages": True}}}})
            assert INTERIM_PREAMBLE_GUIDANCE in prompt_for(claude, platform="mattermost")

            # Local CLI overrides (display.platforms.cli.interim_assistant_messages) win over global setting.
            write_cfg({"display": {"platforms": {"cli": {"interim_assistant_messages": False}}}})
            for plat in (None, "local", "cli"):
                assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, platform=plat), plat
            write_cfg({"display": {"interim_assistant_messages": False, "platforms": {"cli": {"interim_assistant_messages": True}}}})
            for plat in (None, "local", "cli"):
                assert INTERIM_PREAMBLE_GUIDANCE in prompt_for(claude, platform=plat), plat

            # Global display.interim_assistant_messages: false suppresses the line on Telegram, CLI, and Desktop.
            write_cfg({"display": {"interim_assistant_messages": False}})
            for plat in ("telegram", "cli", "desktop"):
                assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, platform=plat), plat

            # Frozen at first prompt build (prompt cache stability): later config flip does not alter rebuild bytes.
            write_cfg({"display": {"interim_assistant_messages": True}})
            agent = _make_agent(model=claude, platform="desktop", valid_tool_names=["terminal"], _tool_use_enforcement="auto")
            first = _stable_prompt(agent)
            assert INTERIM_PREAMBLE_GUIDANCE in first
            write_cfg({"display": {"interim_assistant_messages": False}})
            assert _stable_prompt(agent) == first

            # Unreadable/corrupt config.yaml fails closed (off) rather than claiming interim text is shown.
            cfg_file.write_text(":::bad: [yaml\n", encoding="utf-8")
            assert INTERIM_PREAMBLE_GUIDANCE not in prompt_for(claude, platform="telegram")

    def test_gpt_is_told_to_batch_with_a_helper_only_when_it_can_run_one(self):
        from agent.model_guidance.follow_through import GPT_BATCH_GUIDANCE

        def told(model, *tools, **fields):
            return GPT_BATCH_GUIDANCE in _stable_prompt(
                _make_agent(model=model, valid_tool_names=["terminal", *tools], _tool_use_enforcement="auto", **fields))

        gpt = "openai/gpt-6.3-astra"
        assert told(gpt, "execute_code") and not told(gpt)
        assert not told("anthropic/claude-opus-5.6", "execute_code") and not told(gpt, "execute_code", platform="cron")

    def test_scripted_runs_count_as_unattended_and_stay_so(self, monkeypatch):
        from gateway.session_finite import finite_turn_scope

        gpt = "openai/gpt-6.3-astra"
        with finite_turn_scope(True):  # `hermes chat -q`: a person typed it
            assert self._block(gpt) == "attended"
        with finite_turn_scope(True, hermes_launched=True):
            assert self._block(gpt) == "unattended"
        agent = _make_agent(valid_tool_names=["terminal"], model=gpt, _tool_use_enforcement="auto")
        with finite_turn_scope(True, unattended=True):  # `hermes -z`
            first = _stable_prompt(agent)
        assert self.UNATTENDED in first and _stable_prompt(agent) == first  # a rebuild outside the turn: same bytes
        monkeypatch.setattr("agent.delegation_context.owned_kanban_task", lambda: "t1")
        assert self._block(gpt) == "unattended"

    def test_explicit_opt_in_reaches_unattended_claude(self):
        for keys in ((True,), (["claude"],), ("auto", True)):
            assert self._block("anthropic/claude-opus-5.6", *keys, platform="cron") == "unattended", keys

    def test_both_config_keys_keep_working(self):
        gpt, other = "openai/gpt-6.3-astra", "mycorp/custom-llm-7b"
        assert self._block(gpt, False) is None and self._block(gpt, ["qwen"]) is None
        assert self._block(other, True) == self._block(other, ["custom-llm"]) == "attended"
        # The key of the removed second block: an explicit opt-in still counts, "auto" and false add nothing.
        assert self._block(other, False, True) == self._block(other, "auto", ["custom-llm"]) == "attended"
        assert self._block(gpt, False, "auto") is None and self._block(gpt, "auto", False) == "attended"


class TestNamedProfileHintIntegration:
    """The same defect through the REAL resolution chain (#72894).

    ``TestNamedProfileHint`` mocks ``get_hermes_home``,
    ``get_default_hermes_root`` and ``_resolve_active_profile_name``, so it
    validates template rendering but not the relationship that causes the bug:
    ``_resolve_active_profile_name`` returns a named profile *only* when the
    active home is already ``<root>/profiles/<name>``, which is exactly why
    appending that suffix again doubled it. Drive it with a real
    ``HERMES_HOME`` and no resolver mocks.
    """

    def test_real_hermes_home_under_profiles_renders_correct_paths(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / ".hermes"
        profile_home = root / "profiles" / "coder"
        profile_home.mkdir(parents=True)

        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.setenv("HERMES_HOME", str(profile_home))
        monkeypatch.delenv("TERMINAL_CWD", raising=False)

        # Sanity-check the real chain before asserting on the prompt.
        from agent.file_safety import _resolve_active_profile_name
        from hermes_constants import get_default_hermes_root, get_hermes_home

        assert _resolve_active_profile_name() == "coder"
        assert get_hermes_home() == profile_home
        assert get_default_hermes_root() == root

        agent = _make_agent(valid_tool_names=["read_file"])
        with patch("agent.coding_context._coding_mode", return_value="off"):
            prompt = "\n\n".join(_prompt_parts(agent).values())

        assert "Active Hermes profile: coder." in prompt
        assert f"reads and writes {profile_home}/." in prompt
        # The doubled form must not appear anywhere.
        assert f"{profile_home}/profiles/coder" not in prompt
        # Default-profile pointers belong at the root, not inside the profile.
        assert f"The default profile's data lives at {root}/skills/" in prompt
        assert f"{profile_home}/skills/" not in prompt

    def test_real_default_home_renders_default_branch(self, tmp_path, monkeypatch):
        """HERMES_HOME at the root resolves to the default profile, unchanged."""
        root = tmp_path / ".hermes"
        root.mkdir(parents=True)

        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        monkeypatch.setenv("HERMES_HOME", str(root))
        monkeypatch.delenv("TERMINAL_CWD", raising=False)

        from agent.file_safety import _resolve_active_profile_name

        assert _resolve_active_profile_name() == "default"

        agent = _make_agent(valid_tool_names=["read_file"])
        with patch("agent.coding_context._coding_mode", return_value="off"):
            prompt = "\n\n".join(_prompt_parts(agent).values())

        assert "Active Hermes profile: default." in prompt
        assert f"under {root}/profiles/<name>/." in prompt


def test_stable_tier_is_identical_across_homes(tmp_path, monkeypatch):
    """The profile line names the home path, so it must live outside the stable tier:
    every home/profile on a host then shares one cacheable stable prefix."""
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    tiers = []
    for name in ("a", "b"):
        root = tmp_path / name / ".hermes"
        root.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", lambda root=root: root.parent)
        monkeypatch.setenv("HERMES_HOME", str(root))
        with patch("agent.coding_context._coding_mode", return_value="off"):
            parts = _prompt_parts(_make_agent(valid_tool_names=["read_file"]))
        assert f"under {root}/profiles/<name>/." in parts["volatile"]
        tiers.append(parts["stable"])
    assert tiers[0] == tiers[1]


def test_build_system_prompt_records_stable_prefix():
    agent = _make_agent()
    with (
        patch("agent.prompt_builder.load_soul_md", return_value=""),
        patch("agent.prompt_builder.build_environment_hints", return_value=""),
        patch("agent.prompt_builder.build_context_files_prompt", return_value="context"),
    ):
        prompt = build_system_prompt(agent)

    assert prompt.startswith(agent._cached_system_prompt_static)
    assert prompt[len(agent._cached_system_prompt_static):].startswith("\n\ncontext")


def test_coding_prompt_orders_shared_context_before_workspace(monkeypatch):
    """Keep workspace guidance intact after the shared context."""
    from agent import system_prompt

    agent = _make_agent(
        valid_tool_names=["read_file"],
        _parallel_tool_call_guidance=False,
    )
    monkeypatch.setattr(system_prompt, "DEFAULT_AGENT_IDENTITY", "IDENTITY")
    monkeypatch.setattr(system_prompt, "HERMES_AGENT_HELP_GUIDANCE", "HELP")
    monkeypatch.setattr(system_prompt, "HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS", "HELP")
    monkeypatch.setattr(system_prompt, "STEER_CHANNEL_NOTE", "STEER")
    monkeypatch.setattr(system_prompt, "get_hermes_home", lambda: Path("/hermes"))

    # Production renders this as str(get_hermes_home()) + "/profiles/<name>/",
    # and str(Path("/hermes")) is platform-dependent (backslash on Windows) —
    # build the expectation the same way instead of hardcoding "/hermes".
    _home_str = str(Path("/hermes"))
    expected_profile = (
        "Active Hermes profile: default. Other profiles (if any) live "
        f"under {_home_str}/profiles/<name>/. Each profile has its own skills/, "
        "plugins/, cron/, and memories/ that affect a different session than "
        "this one. Do not modify another profile's skills/plugins/cron/memories "
        "unless the user explicitly directs you to."
    )
    expected = "\n\n".join((
        "IDENTITY",
        "HELP",
        "STEER",
        "CODING_STABLE",
        "SYSTEM_MESSAGE",
        "CONTEXT_FILES",
        "WORKSPACE",
        "Operator instructions (from config):\nOPERATOR",
        expected_profile,
        "Conversation started: Friday, January 02, 2026",
    ))

    with (
        patch("agent.prompt_builder.load_soul_md", return_value=""),
        patch("agent.prompt_builder.build_environment_hints", return_value=""),
        patch("agent.prompt_builder.build_context_files_prompt", return_value="CONTEXT_FILES"),
        patch(
            "agent.coding_context.coding_system_prompt_parts",
            return_value=(
                ["CODING_STABLE"],
                ["WORKSPACE"],
                ["Operator instructions (from config):\nOPERATOR"],
            ),
        ),
        patch("agent.file_safety._resolve_active_profile_name", return_value="default"),
        patch("hermes_time.now", return_value=datetime(2026, 1, 2)),
    ):
        prompt = build_system_prompt(agent, system_message="SYSTEM_MESSAGE")

    assert prompt == expected
    assert agent._cached_system_prompt_static == "\n\n".join(expected.split("\n\n")[:4])


class TestTelegramRichMessagesHint:
    """Verify that TELEGRAM_RICH_MESSAGES_HINT is conditionally included."""

    def test_base_hint_without_rich_messages(self, monkeypatch):
        """When rich_messages is False, only the base hint is used."""
        agent = _make_agent(platform="telegram")
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {
                "gateway": {"platforms": {"telegram": {"extra": {"rich_messages": False}}}}
            }
            stable = _stable_prompt(agent)
        assert "Standard Markdown auto-converts" in stable
        assert "lean into it" not in stable
        assert "task lists" not in stable

    def test_rich_hint_with_rich_messages_enabled(self, monkeypatch):
        """When rich_messages is True in gateway.platforms, the extension
        is appended (the canonical/primary location)."""
        agent = _make_agent(platform="telegram")
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {
                "gateway": {"platforms": {"telegram": {"extra": {"rich_messages": True}}}}
            }
            stable = _stable_prompt(agent)
        assert "lean into it" in stable
        assert "task lists" in stable
        assert "math/formulas" in stable
        # The base hint's "(no tables)" steer must be explicitly superseded, after it, not left to contradict.
        assert stable.index("does not apply") > stable.index("(no tables)")

    def test_top_level_overrides_gateway_rich_messages(self):
        """Top-level ``platforms.telegram.extra`` wins over gateway.platforms
        at the leaf, matching the adapter's merge precedence."""
        agent = _make_agent(platform="telegram")
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {
                "gateway": {"platforms": {"telegram": {"extra": {"rich_messages": False}}}},
                "platforms": {"telegram": {"extra": {"rich_messages": True}}},
            }
            stable = _stable_prompt(agent)
        assert "lean into it" in stable

    def test_gateway_extra_other_keys_does_not_block_top_level_rich_messages(self):
        """When gateway.platforms.telegram.extra has other keys but not
        rich_messages, the top-level rich_messages still activates."""
        agent = _make_agent(platform="telegram")
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {
                "gateway": {"platforms": {"telegram": {"extra": {"disable_link_previews": True}}}},
                "platforms": {"telegram": {"extra": {"rich_messages": True}}},
            }
            stable = _stable_prompt(agent)
        assert "lean into it" in stable



    def test_gateway_rich_messages_integration_via_real_config(self, tmp_path, monkeypatch):
        """End-to-end through the real config-resolution chain: a config.yaml
        under HERMES_HOME with ``gateway.platforms.telegram.extra.rich_messages``
        must activate the rich hint. ``load_config_readonly`` is NOT mocked here,
        so this guards against the exact path-mismatch bug this PR fixes.
        """
        config_yaml = (
            "gateway:\n"
            "  platforms:\n"
            "    telegram:\n"
            "      extra:\n"
            "        rich_messages: true\n"
        )
        home = tmp_path / "hermes_home"
        home.mkdir()
        (home / "config.yaml").write_text(config_yaml)

        monkeypatch.setenv("HERMES_HOME", str(home))
        # Point config resolution at the temp file without mocking the loader:
        # mirror the pattern used in test_config_env_expansion.py.
        from hermes_cli import config as _cfgmod
        monkeypatch.setattr(_cfgmod, "get_config_path", lambda: home / "config.yaml")

        agent = _make_agent(platform="telegram")
        stable = _stable_prompt(agent)
        assert "lean into it" in stable
        assert "task lists" in stable

    def test_malformed_extra_value_falls_back_to_base_hint(self, tmp_path, monkeypatch):
        """A truthy non-mapping ``extra`` must not crash prompt construction —
        it should fail open to the base hint (Tek's fail-open concern).
        """
        agent = _make_agent(platform="telegram")
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {
                "gateway": {"platforms": {"telegram": {"extra": "not-a-map"}}}
            }
            stable = _stable_prompt(agent)
        assert "Standard Markdown auto-converts" in stable
        assert "lean into it" not in stable


_SKILLS = "SKILLS_INDEX_SENTINEL"
_CONTEXT = "CONTEXT_FILES_SENTINEL"


def _build(builder, **overrides):
    """Run a build_* function with skills + context files present."""
    agent = _make_agent(valid_tool_names=["skills_list"], **overrides)
    with (
        patch("agent.prompt_builder.load_soul_md", return_value=""),
        patch("agent.prompt_builder.build_environment_hints", return_value=""),
        patch("agent.prompt_builder.build_context_files_prompt", return_value=_CONTEXT),
        patch("tools.schemas.get_toolset_for_tool", return_value=None),
        patch("agent.prompt_builder.build_skills_system_prompt", return_value=_SKILLS),
    ):
        return builder(agent)


class TestSkillsInVolatileBand:
    """The skills index is runtime-mutable, so it lives in the volatile band,
    not the stable band, to keep the cached stable prefix reusable when a
    rebuild picks up a skill change."""

    def test_skills_lead_the_volatile_band(self):
        parts = _build(build_system_prompt_parts)
        assert parts["volatile"].startswith(_SKILLS)

    def test_full_order_is_stable_context_then_skills(self):
        # build_system_prompt joins stable + context + volatile, so the skills
        # index renders after the context files and before the per-turn
        # memory/timestamp tail.
        full = _build(build_system_prompt)
        assert full.index(_CONTEXT) < full.index(_SKILLS)
        assert full.index(_SKILLS) < full.index("Conversation started:")


class TestMemoryProviderSystemPromptGating:
    """Issue #81014: the provider's ``system_prompt_block()`` must be gated
    on the same ``memory_provider_tools_enabled`` check as tool injection.
    Otherwise the agent receives instructions for tools that don't exist in
    its tool surface.
    """

    @staticmethod
    def _make_fake_manager(prompt_block: str):
        """Build a MemoryManager-like object exposing only what
        ``build_system_prompt_parts`` touches."""
        from unittest.mock import MagicMock
        mgr = MagicMock()
        mgr.build_system_prompt.return_value = prompt_block
        return mgr

    def _agent(self, *, enabled_toolsets, disabled_toolsets, prompt_block):
        return _make_agent(
            valid_tool_names=["skills_list"],
            enabled_toolsets=enabled_toolsets,
            disabled_toolsets=disabled_toolsets,
            _memory_manager=self._make_fake_manager(prompt_block),
        )

    def test_block_injected_when_memory_toolset_enabled(self):
        block = "PROVIDER_BLOCK_SENTINEL"
        agent = self._agent(
            enabled_toolsets=["memory"],
            disabled_toolsets=None,
            prompt_block=block,
        )
        full = _build(build_system_prompt, _memory_manager=agent._memory_manager,
                      enabled_toolsets=["memory"], disabled_toolsets=None)
        assert block in full

    def test_block_dropped_when_memory_toolset_disabled(self):
        block = "PROVIDER_BLOCK_SENTINEL"
        agent = self._agent(
            enabled_toolsets=None,
            disabled_toolsets=["memory"],
            prompt_block=block,
        )
        full = _build(build_system_prompt, _memory_manager=agent._memory_manager,
                      enabled_toolsets=None, disabled_toolsets=["memory"])
        assert block not in full

    def test_block_dropped_when_memory_not_in_enabled_toolsets(self):
        block = "PROVIDER_BLOCK_SENTINEL"
        agent = self._agent(
            enabled_toolsets=["web_search"],
            disabled_toolsets=None,
            prompt_block=block,
        )
        full = _build(build_system_prompt, _memory_manager=agent._memory_manager,
                      enabled_toolsets=["web_search"], disabled_toolsets=None)
        assert block not in full


class TestSessionStartLike:
    """'Conversation started:' must reference the session's real start, not
    the date the system prompt was (re)built.  Builds happen on compression,
    fresh-agent gateway turns, and resume paths; stamping build time made a
    chat drift 'started' forward across midnight."""

    def test_prefers_lineage_root_over_rotated_segment_id(self):
        """Compaction rotates session ids; each rotation embeds its own
        mint time. The birth date must come from the lineage ROOT so a
        Bot Mode forever-chat keeps knowing when it was first born
        (#98426)."""
        from agent.system_prompt import _session_start_like

        class _Db:
            def get_conversation_root(self, sid):
                assert sid == "20260615_090000_seg9"
                return "20260101_120000_root"

        now = datetime(2026, 6, 16, 9, 0, tzinfo=ZoneInfo("UTC"))
        agent = SimpleNamespace(
            session_id="20260615_090000_seg9",
            session_start=datetime(2026, 6, 15, 9, 0),
            _session_db=_Db(),
        )
        start = _session_start_like(agent, now)
        assert start.strftime("%Y-%m-%d") == "2026-01-01"

    def test_lineage_walk_failure_falls_open_to_segment_id(self):
        from agent.system_prompt import _session_start_like

        class _Db:
            def get_conversation_root(self, sid):
                raise RuntimeError("db locked")

        now = datetime(2026, 6, 16, 9, 0, tzinfo=ZoneInfo("UTC"))
        agent = SimpleNamespace(
            session_id="20260615_090000_seg9",
            session_start=datetime(2026, 6, 15, 9, 0),
            _session_db=_Db(),
        )
        start = _session_start_like(agent, now)
        assert start.strftime("%Y-%m-%d") == "2026-06-15"

    def test_nontimestamp_root_falls_through_to_segment_id(self):
        """A root id without an embedded stamp (legacy/imported lineage)
        must not break the ladder — rung 1 still applies."""
        from agent.system_prompt import _session_start_like

        class _Db:
            def get_conversation_root(self, sid):
                return "imported-legacy-root"

        now = datetime(2026, 6, 16, 9, 0, tzinfo=ZoneInfo("UTC"))
        agent = SimpleNamespace(
            session_id="20260615_090000_seg9",
            session_start=datetime(2026, 6, 15, 9, 0),
            _session_db=_Db(),
        )
        start = _session_start_like(agent, now)
        assert start.strftime("%Y-%m-%d") == "2026-06-15"

    def test_falls_back_to_now_when_no_start_known(self):
        from agent.system_prompt import _session_start_like

        now = datetime(2026, 1, 2, 9, 0, tzinfo=ZoneInfo("UTC"))
        assert _session_start_like(SimpleNamespace(session_id=""), now) == now

    def test_nonmatching_session_id_uses_session_start(self):
        from agent.system_prompt import _session_start_like

        now = datetime(2026, 1, 2, 9, 0, tzinfo=ZoneInfo("UTC"))
        agent = SimpleNamespace(
            session_id="plugin-section-test",
            session_start=datetime(2026, 1, 1, 7, 30),
        )
        start = _session_start_like(agent, now)
        assert start.strftime("%Y-%m-%d") == "2026-01-01"

    @pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs a POSIX process timezone switch")
    def test_stamp_from_other_dst_half_keeps_its_own_offset(self):
        """A naive stamp takes the UTC offset in force at that stamp, not today's:
        a January 00:30 London session read on a summer day rendered as January 14.
        Both halves are checked so the test bites whichever season it runs in."""
        from agent.system_prompt import _session_start_like

        london = ZoneInfo("Europe/London")
        original_tz = os.environ.get("TZ")
        try:
            os.environ["TZ"] = "Europe/London"
            time.tzset()
            for sid, now, expected in (
                ("20260115_003000_jan", datetime(2026, 7, 16, 9, 0, tzinfo=london), "2026-01-15T00:30:00+00:00"),
                ("20260715_003000_jul", datetime(2026, 12, 16, 9, 0, tzinfo=london), "2026-07-15T00:30:00+01:00"),
            ):
                start = _session_start_like(SimpleNamespace(session_id=sid), now)
                assert start.isoformat() == expected
        finally:
            if original_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original_tz
            time.tzset()


def test_conversation_start_uses_session_start_not_build_time(monkeypatch):
    """Regression: a session that started on Jan 1 must still read
    'Conversation started: Thursday, January 01' even when the prompt is
    rebuilt on Jan 2 (the rebuild-drift bug)."""
    from agent import system_prompt

    agent = _make_agent(
        valid_tool_names=["read_file"],
        _parallel_tool_call_guidance=False,
        session_id="20260101_120000_abc123",
    )
    monkeypatch.setattr(system_prompt, "DEFAULT_AGENT_IDENTITY", "IDENTITY")
    monkeypatch.setattr(system_prompt, "HERMES_AGENT_HELP_GUIDANCE", "HELP")
    monkeypatch.setattr(system_prompt, "HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS", "HELP")
    monkeypatch.setattr(system_prompt, "STEER_CHANNEL_NOTE", "STEER")
    monkeypatch.setattr(system_prompt, "get_hermes_home", lambda: Path("/hermes"))

    with (
        patch("agent.prompt_builder.load_soul_md", return_value=""),
        patch("agent.prompt_builder.build_environment_hints", return_value=""),
        patch("agent.prompt_builder.build_context_files_prompt", return_value="CONTEXT_FILES"),
        patch(
            "agent.coding_context.coding_system_prompt_parts",
            return_value=([], [], []),
        ),
        patch("agent.file_safety._resolve_active_profile_name", return_value="default"),
        # The system prompt is rebuilt a day LATER than the session start.
        patch("hermes_time.now", return_value=datetime(2026, 1, 2, 9, 0)),
    ):
        prompt = build_system_prompt(agent, system_message="SYSTEM_MESSAGE")

    assert "Conversation started: Thursday, January 01, 2026" in prompt
    assert "Conversation started: Friday" not in prompt

class TestConversationStartedTwoLine:
    """Maintainer design on top of #96224's anchor: long-lived sessions get a
    second 'as of the last context rebuild' line so a model in a forever-chat
    (Bot Mode, messenger channels) is not led to believe it still lives on
    the session's birth day. Same-day sessions keep the one-line shape."""

    def _agent(self, session_id):
        return _make_agent(
            session_id=session_id, session_start=None,
            _bot_chat_timeless_prompt=False,
        )

    def _volatile(self, agent):
        import agent.system_prompt as sp
        parts = sp.build_system_prompt_parts(agent)
        return parts["volatile"]

    def test_old_session_gets_rebuild_date_line(self):
        vol = self._volatile(self._agent("20200110_090000_old"))
        assert "Conversation started:" in vol
        assert "as of the last context rebuild" in vol

    def test_same_day_session_keeps_single_line(self):
        from hermes_time import now as hermes_now
        sid = hermes_now().strftime("%Y%m%d_%H%M%S_fresh")
        vol = self._volatile(self._agent(sid))
        assert "Conversation started:" in vol
        assert "as of the last context rebuild" not in vol

    def test_surrogate_zone_name_does_not_abort_prompt(self):
        # Windows cp1252 zone name decoded under a UTF-8 LC_CTYPE; strftime("%Z") raised (#102910).
        from datetime import timedelta, timezone
        current = datetime(2026, 7, 14, 13, 5, tzinfo=timezone(timedelta(hours=2), "Paris, Madrid (heure d'\udce9t\udce9)"))
        with patch("hermes_time.now", return_value=current):
            vol = self._volatile(self._agent("20260714_090000_fresh"))

        json.dumps(vol, ensure_ascii=False).encode("utf-8")
        assert "Conversation started: Tuesday, July 14, 2026" in vol
        assert "Paris, Madrid (heure d'" in vol and "UTC+02:00" in vol

    def test_timeless_bot_chat_unaffected(self):
        agent = self._agent("20200110_090000_old")
        agent._bot_chat_timeless_prompt = True
        vol = self._volatile(agent)
        assert "Conversation started:" not in vol
        assert "as of the last context rebuild" not in vol


class TestSessionReadsThroughTheStorageInterface:
    """An agent carrying a writer handle reads its session through the handle; the store beside it is never called."""

    @staticmethod
    def _agent(handle, **fields):
        from unittest.mock import MagicMock

        return SimpleNamespace(_session_db=MagicMock(), persistence=handle, **fields)

    def test_session_start_reads_the_lineage_root(self):
        from unittest.mock import MagicMock

        from agent.system_prompt import _session_start_like

        handle = SimpleNamespace(read_only=False, lineage=MagicMock())
        handle.lineage.conversation_root.return_value = "20260101_120000_root"
        agent = self._agent(handle, session_id="20260615_090000_seg9", session_start=datetime(2026, 6, 15, 9, 0))
        start = _session_start_like(agent, datetime(2026, 6, 16, 9, 0, tzinfo=ZoneInfo("UTC")))
        assert start.strftime("%Y-%m-%d") == "2026-01-01"
        handle.lineage.conversation_root.assert_called_once_with("20260615_090000_seg9")
        assert agent._session_db.method_calls == []

    def test_agent_home_is_the_handles_profile(self, tmp_path):
        from agent.system_prompt import _agent_home

        handle = SimpleNamespace(read_only=False, scope=SimpleNamespace(profile_dir=tmp_path / "bot"))
        assert _agent_home(self._agent(handle)) == tmp_path / "bot"

    def test_bot_chat_title_is_read_through_the_handle(self, tmp_path):
        from unittest.mock import MagicMock

        from agent.system_prompt import _bot_mode_parts
        from bots.roster_probe import BOT_CHAT_TITLE

        handle = SimpleNamespace(read_only=False, sessions=MagicMock(), scope=SimpleNamespace(profile_dir=tmp_path))
        handle.sessions.get_title.return_value = BOT_CHAT_TITLE
        agent = self._agent(handle, session_id="sess-1")
        with patch("bots.roster_probe.get_bot_mode_protocol_section", return_value="BOT PROTOCOL") as section, \
                patch("bots.roster_probe.epoch_line", return_value="EPOCH"):
            assert _bot_mode_parts(agent) == ["BOT PROTOCOL", "EPOCH"]
        section.assert_called_once_with(tmp_path, force_refresh=True)
        handle.sessions.get_title.assert_called_once_with("sess-1")
        assert agent._session_db.method_calls == []

    def test_session_prompt_reads_the_persisted_row_through_the_handle(self, tmp_path):
        from agent.system_prompt import _session_prompt
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope

        handle = open_persistence(profile_scope(home=tmp_path))
        try:
            handle.sessions.create(NewSession(session_id="sess-1", source="cli", system_prompt="STORED PROMPT"))
            agent = self._agent(handle, session_id="sess-1")
            assert _session_prompt(agent) == "STORED PROMPT"
            assert agent._session_db.method_calls == []
        finally:
            handle.close()
