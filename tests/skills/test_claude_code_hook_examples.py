"""The claude-code skill's hook examples, run the way Claude Code runs a command hook.

Claude Code hands a command hook its event as JSON on stdin and sets no variable holding the
tool input, so an example that reads one never blocks anything (#160813).
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

REPO = Path(__file__).resolve().parents[2]
SKILL_MD = REPO / "skills/autonomous-ai-agents/claude-code/SKILL.md"
TOOLS = ("sh", "jq", "grep", "xargs")

pytestmark = [
    pytest.mark.platforms("posix"),
    pytest.mark.skipif(not all(map(shutil.which, TOOLS)), reason="a tool the hook examples use is missing"),
]


def _hook_commands(event):
    """Every command the skill documents for *event*, from its fenced JSON blocks."""
    commands = []
    for block in re.findall(r"```json\n(.*?)```", SKILL_MD.read_text(encoding="utf-8"), re.DOTALL):
        try:
            config = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(config, dict):
            continue
        for group in config.get("hooks", config).get(event, ()):
            commands += [hook["command"] for hook in group["hooks"]]
    return commands


def _run_hook(command, tool_input, cwd):
    event = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": tool_input}
    env = {"PATH": os.environ["PATH"], "CLAUDE_PROJECT_DIR": str(cwd)}
    return subprocess.run(["sh", "-c", command], input=json.dumps(event), env=env, cwd=cwd,
                          capture_output=True, text=True, check=False, timeout=30)


def test_pre_tool_use_examples_block_the_command_they_name(tmp_path):
    commands = _hook_commands("PreToolUse")
    assert len(commands) >= 2
    for command in commands:
        blocked = _run_hook(command, {"command": "rm -rf ./build"}, tmp_path)
        assert blocked.returncode == 2, command
        assert blocked.stderr.strip(), command  # exit 2 shows stderr to Claude
        allowed = _run_hook(command, {"command": "ls"}, tmp_path)
        assert allowed.returncode == 0, command


def test_post_tool_use_example_lints_only_the_edited_python_file(tmp_path):
    (command,) = _hook_commands("PostToolUse")
    ruff = tmp_path / "bin" / "ruff"
    ruff.parent.mkdir()
    ruff.write_text('#!/bin/sh\nprintf "%s\\n" "$#" "$@" >> "$CLAUDE_PROJECT_DIR/ruff.args"\n', encoding="utf-8")
    ruff.chmod(0o755)
    seen = tmp_path / "ruff.args"

    def run(file_path):
        event = {"hook_event_name": "PostToolUse", "tool_name": "Write", "tool_input": {"file_path": file_path}}
        env = {"PATH": f"{ruff.parent}{os.pathsep}{os.environ['PATH']}", "CLAUDE_PROJECT_DIR": str(tmp_path)}
        return subprocess.run(["sh", "-c", command], input=json.dumps(event), env=env, cwd=tmp_path,
                              capture_output=True, text=True, check=False, timeout=30)

    assert run("docs/notes.md").returncode == 0
    assert not seen.exists()
    assert run("src/my app/x.py").returncode == 0
    assert seen.read_text(encoding="utf-8").splitlines() == ["4", "check", "--fix", "--", "src/my app/x.py"]
    seen.unlink()
    # The path stays one argument when it holds a line break, and a name that only ends in
    # ".py" once a final line break is dropped is not a Python file: no other file is named.
    assert run("src/two\nlines.py").returncode == 0
    assert seen.read_text(encoding="utf-8") == "4\ncheck\n--fix\n--\nsrc/two\nlines.py\n"
    seen.unlink()
    assert run("src/x.py\n").returncode == 0
    assert not seen.exists()
