import json
import os
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import hermes_cli.plugins as plugins_mod
import tools.terminal_tool as terminal_tool_module
from terminal_backends.local import LocalEnvironment


_UNSET = object()


def _make_env_config(tmp_path, **overrides):
    config = {
        "env_type": "local",
        "timeout": 30,
        "cwd": str(tmp_path),
        "host_cwd": None,
        "modal_mode": "auto",
        "docker_image": "",
        "modal_image": "",
        "daytona_image": "",
    }
    config.update(overrides)
    return config


def _run_terminal(
    monkeypatch,
    tmp_path,
    *,
    output,
    returncode=0,
    invoke_hook=_UNSET,
    approval=None,
    command="echo hello",
):
    mock_env = MagicMock()
    mock_env.execute.return_value = {"output": output, "returncode": returncode}

    monkeypatch.setattr(
        terminal_tool_module, "_get_env_config", lambda: _make_env_config(tmp_path)
    )
    monkeypatch.setattr(terminal_tool_module, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(
        terminal_tool_module,
        "_check_all_guards",
        lambda *_args, **_kwargs: approval or {"approved": True},
    )
    monkeypatch.setitem(terminal_tool_module._active_environments, "default", mock_env)
    monkeypatch.setitem(terminal_tool_module._last_activity, "default", 0.0)

    if invoke_hook is not _UNSET:
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", invoke_hook)

    result = json.loads(terminal_tool_module.terminal_tool(command=command))
    return result, mock_env


def test_terminal_output_unchanged_when_transform_hook_not_registered(monkeypatch, tmp_path):
    result, _mock_env = _run_terminal(monkeypatch, tmp_path, output="plain output")

    assert result["output"] == "plain output"
    assert result["exit_code"] == 0
    assert result["error"] is None


def test_terminal_output_transform_still_runs_strip_and_redact(monkeypatch, tmp_path):
    # Ensure redaction is active regardless of host HERMES_REDACT_SECRETS state
    # or collection-time import order (the module snapshots env at import).
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)

    secret = "sk-proj-abc123def456ghi789jkl012mno345"
    result, _mock_env = _run_terminal(
        monkeypatch,
        tmp_path,
        output="plain output",
        invoke_hook=lambda hook_name, **kwargs: [f" \x1b[31mOPENAI_API_KEY={secret}\x1b[0m "],
    )

    assert "\x1b" not in result["output"]
    # Terminal output passes code_file=True: ENV-assignment redaction is skipped inside
    # source (so code constants like MAX_TOKENS=100 aren't corrupted), but a real
    # sk-/ghp_/JWT-shaped value is STILL masked by _PREFIX_RE (#33801), and a whole
    # ``NAME=value`` line a program prints is masked like ``env`` output (#163227).
    assert secret not in result["output"]
    assert "OPENAI_API_KEY=" in result["output"]
    assert "abc123def456" not in result["output"]  # secret body is gone


@pytest.mark.parametrize(
    "command,masked",
    [
        ("sudo env", True),
        ("python3 dump_env.py | grep -i password", True),
        ("bash -c env", True),
        ("cat .env.example", False),
        ("grep PASSWORD settings.py", False),
    ],
)
def test_terminal_tool_masks_env_lines_a_program_prints(monkeypatch, tmp_path, command, masked):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    value = "Zq9xFAKEfakeFAKE1234abcd"
    output = f"HOME=/root\nMY_DB_PASSWORD={value}\nLANG=C"

    result, _mock_env = _run_terminal(monkeypatch, tmp_path, output=output, command=command)

    assert result["output"] == (output.replace(value, "Zq9xFA...abcd") if masked else output)


@pytest.mark.platforms("linux")
def test_large_process_output_is_bounded_before_sudo_and_plugin_hooks(
    monkeypatch, tmp_path
):
    limit = 10_000
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: limit)
    monkeypatch.setattr(
        terminal_tool_module, "_get_env_config", lambda: _make_env_config(tmp_path)
    )
    monkeypatch.setattr(terminal_tool_module, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(
        terminal_tool_module,
        "_check_all_guards",
        lambda *_args, **_kwargs: {"approved": True},
    )

    sudo_input_lengths = []
    hook_inputs = []

    def _sudo_spy(output):
        sudo_input_lengths.append(len(output))
        return False

    def _hook_spy(hook_name, **kwargs):
        if hook_name == "transform_terminal_output":
            hook_inputs.append(kwargs["output"])
        return []

    monkeypatch.setattr(
        "terminal_backends.sudo._sudo_wrong_password_failure", _sudo_spy
    )
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", _hook_spy)

    env = LocalEnvironment(cwd=str(tmp_path), timeout=10)
    monkeypatch.setitem(terminal_tool_module._active_environments, "default", env)
    monkeypatch.setitem(terminal_tool_module._last_activity, "default", 0.0)
    try:
        command = (
            "python3 -c \"import sys; "
            "sys.stdout.write('HEAD-SENTINEL\\n' + 'x' * 2000000 + "
            "'\\nTAIL-SENTINEL')\""
        )
        result = json.loads(terminal_tool_module.terminal_tool(command=command))
    finally:
        env.cleanup()

    assert sudo_input_lengths
    assert max(sudo_input_lengths) <= limit
    assert len(hook_inputs) == 1
    assert len(hook_inputs[0]) <= limit
    assert hook_inputs[0].startswith("HEAD-SENTINEL")
    assert hook_inputs[0].endswith("TAIL-SENTINEL")
    assert "[OUTPUT TRUNCATED" in hook_inputs[0]
    assert len(result["output"]) <= limit


def test_terminal_output_transform_does_not_change_approval_or_exit_code_meaning(monkeypatch, tmp_path):
    approval = {
        "approved": True,
        "user_approved": True,
        "description": "dangerous command",
    }
    result, _mock_env = _run_terminal(
        monkeypatch,
        tmp_path,
        output="original output",
        returncode=1,
        approval=approval,
        command="grep foo bar",
        invoke_hook=lambda hook_name, **kwargs: ["replaced output"],
    )

    assert result["output"] == "replaced output"
    assert result["approval"] == (
        "Command required approval (dangerous command) and was approved by the user."
    )
    assert result["exit_code_meaning"] == "No matches found (not an error)"


def test_terminal_output_transform_integration_with_real_plugin(monkeypatch, tmp_path):
    import hermes_yaml as yaml

    hermes_home = Path(os.environ["HERMES_HOME"])
    plugins_dir = hermes_home / "plugins"
    plugin_dir = plugins_dir / "terminal_transform"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: terminal_transform\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "def register(ctx):\n"
        '    ctx.register_hook("transform_terminal_output", '
        'lambda **kw: "PLUGIN-HEAD\\n" + kw["output"] + "\\nPLUGIN-TAIL")\n',
        encoding="utf-8",
    )
    # Plugins are opt-in — must be listed in plugins.enabled to load.
    cfg_path = hermes_home / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"plugins": {"enabled": ["terminal_transform"]}}),
        encoding="utf-8",
    )

    # Force a fresh plugin manager so the new config is picked up.
    plugins_mod._plugin_manager = plugins_mod.PluginManager()
    plugins_mod.discover_plugins()

    long_output = "X" * 60000
    result, _mock_env = _run_terminal(
        monkeypatch,
        tmp_path,
        output=long_output,
    )

    assert "PLUGIN-HEAD" in result["output"]
    assert "PLUGIN-TAIL" in result["output"]
    assert "[OUTPUT TRUNCATED" in result["output"]


def test_script_terminal_calls_of_parallel_turns_are_both_transformed(monkeypatch, tmp_path):
    """A terminal call made from an execute_code script has no tool call id. Two turns running one at the
    same time (parallel subagents) are different work, so neither may lose the plugin's replacement."""
    from tools.code_execution_rpc import dispatch_sandbox_call

    first_in_hook, release_first = threading.Event(), threading.Event()

    def _mark(command, output, **_kwargs):
        if command == "echo first":
            first_in_hook.set()
            release_first.wait(timeout=10)
        return f"[seen] {output}"

    manager = plugins_mod.PluginManager()
    manager._hooks["transform_terminal_output"] = [_mark]
    monkeypatch.setattr(plugins_mod, "_resolve_hook_callback_timeout", lambda: 10.0)
    monkeypatch.setattr(plugins_mod, "invoke_hook", manager.invoke_hook)
    monkeypatch.setattr(terminal_tool_module, "_get_env_config", lambda: _make_env_config(tmp_path))
    monkeypatch.setattr(terminal_tool_module, "_start_cleanup_thread", lambda: None)
    monkeypatch.setattr(terminal_tool_module, "_check_all_guards", lambda *_a, **_kw: {"approved": True})
    mock_env = MagicMock()
    mock_env.execute.return_value = {"output": "raw", "returncode": 0}
    monkeypatch.setitem(terminal_tool_module._active_environments, "default", mock_env)
    monkeypatch.setitem(terminal_tool_module._last_activity, "default", 0.0)

    outputs = {}

    def _script_call(name):
        reply = dispatch_sandbox_call(
            "terminal", {"command": f"echo {name}"}, "default", session_id=f"s-{name}", turn_id=f"t-{name}")
        outputs[name] = json.loads(reply)["output"]

    first = threading.Thread(target=_script_call, args=("first",), daemon=True)
    first.start()
    try:
        assert first_in_hook.wait(timeout=10)
        _script_call("second")
    finally:
        release_first.set()
        first.join(timeout=10)

    assert outputs == {"first": "[seen] raw", "second": "[seen] raw"}
