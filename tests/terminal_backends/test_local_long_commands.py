"""Git Bash must execute complete wrappers beyond its Windows -c limit (#156436)."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.tools._child_env_fixtures import child_env as _isolated_child_env
from terminal_backends import local as local_env
from terminal_backends.local import LocalEnvironment, _find_bash, _stage_bash_command
from tools.builtin.files.operations import ShellFileOperations


@pytest.fixture(name="local_shell")
def _local_shell(_isolated_child_env, monkeypatch):  # health: allow F811 -- pytest injects the imported fixture by its name
    script_dir = _isolated_child_env / "shell files ' 雪"
    script_dir.mkdir()
    monkeypatch.setenv("TERMINAL_TEMP_DIR", str(script_dir))
    env = LocalEnvironment(cwd=str(_isolated_child_env), timeout=30)
    try:
        yield env
    finally:
        env.cleanup()


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("padding", ["short", "x" * 40_000, "\U0001f600" * 9_000],
                         ids=["short", "beyond-createprocess-limit", "long-non-bmp"])
def test_complete_command_preserves_stdin_status_and_session(local_shell, padding):
    env = local_shell
    script_dir = Path(env.get_temp_dir())
    original_files = set(script_dir.iterdir())
    next_cwd = Path(env.cwd) / "next"
    next_cwd.mkdir()
    payload = "literal $value 'quotes' 雪"
    result = env.execute(
        f"# {padding}\n"
        "cd next\n"
        "export LONG_COMMAND_STATE=preserved\n"
        "IFS= read -r payload\n"
        "printf '%s\\n' \"$payload\"\n"
        "(exit 23)",
        stdin_data=payload + "\n",
    )
    assert result["returncode"] == 23, result
    assert result["output"].strip() == payload
    assert Path(env.cwd).resolve() == next_cwd.resolve()
    followup = env.execute("printf '%s' \"$LONG_COMMAND_STATE\"")
    assert followup["returncode"] == 0, followup
    assert followup["output"] == "preserved"
    assert set(script_dir.iterdir()) == original_files


@pytest.mark.platforms("windows")
def test_many_config_declared_keys_keep_terminal_and_file_reads_working(local_shell):
    env = local_shell
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(exist_ok=True)
    names = [f"CUSTOM_PROVIDER_{index:02d}_API_KEY" for index in range(20)]
    (home / "config.yaml").write_text(json.dumps({
        "providers": {f"provider{index}": {"key_env": name}
                      for index, name in enumerate(names)},
    }), encoding="utf-8")
    source = Path(env.cwd) / "payload.txt"
    source.write_text("file contents\n", encoding="utf-8", newline="\n")
    result = env.execute("printf 'terminal works\\n'; cat payload.txt")
    assert result["returncode"] == 0, result
    assert result["output"] == "terminal works\nfile contents\n"


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("key_count", [0, 20], ids=["argv", "staged"])
def test_backslashes_reach_bash_unchanged_on_both_transports(local_shell, key_count):
    """Enough ``key_env`` names push every wrapper over the ``-c`` limit, so the same search moves
    from argv, where Git Bash folds ``\\\\`` to ``\\``, to a staged file, where it does not (#92260)."""
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({
        "providers": {f"provider{index}": {"key_env": f"CUSTOM_PROVIDER_{index:02d}_API_KEY"}
                      for index in range(key_count)},
    }), encoding="utf-8")
    source = Path(local_shell.cwd) / "sample.txt"
    source.write_text('release v1.2.3\nvalue = x"y\nC:\\Users\\x\n', encoding="utf-8", newline="\n")
    ops = ShellFileOperations(local_shell)
    for pattern in (r"v\d\.2\.3", r"\brelease\b", r"x\"y", r"C:\\Users\\x"):
        found = ops.search(pattern, path=str(source))
        assert (found.error, found.total_count) == (None, 1), (pattern, found)

    ran = local_shell.execute(r"printf '%s\n' 'a\\d' '\\srv\share'")
    assert ran["output"].splitlines() == [r"a\\d", r"\\srv\share"], ran


def test_staged_command_that_bash_cannot_read_fails_instead_of_succeeding(tmp_path):
    staged, wrapper = _stage_bash_command(
        'IFS= read -r line; printf \'%s|%s|%s\\n\' "$0" "$1" "$line"; (exit 7)', str(tmp_path))
    ran = subprocess.run([_find_bash(), "-c", wrapper, "zero", "one"], input="stdin\n", check=False,
                         capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert (ran.returncode, ran.stdout) == (7, "zero|one|stdin\n"), ran
    assert not os.path.exists(staged)

    staged, wrapper = _stage_bash_command("printf ran", str(tmp_path))
    os.unlink(staged)
    missing = subprocess.run([_find_bash(), "-c", wrapper], check=False, capture_output=True,
                             text=True, encoding="utf-8", timeout=30)
    assert missing.returncode == 126, missing
    assert missing.stdout == ""
    assert "missing or unreadable" in missing.stderr


@pytest.mark.platforms("windows")
def test_spawn_failure_removes_the_staged_command(local_shell, monkeypatch):
    script_dir = Path(local_shell.get_temp_dir())
    original_files = set(script_dir.iterdir())

    staged: list[Path] = []

    def _refuse(*_args, **_kwargs):
        staged.extend(path for path in script_dir.iterdir() if path.name.startswith("hermes-command-"))
        raise ValueError("embedded null character")

    bash = _find_bash()  # resolve before Popen refuses: the Git Bash probe spawns too
    monkeypatch.setattr(local_env, "_find_bash", lambda: bash)
    monkeypatch.setattr(local_env.subprocess, "Popen", _refuse)
    with pytest.raises(ValueError):
        local_shell._run_bash("# " + "x" * 9_000 + "\ntrue")
    assert staged, "the spawn must fail after the command was staged"
    assert set(script_dir.iterdir()) == original_files
