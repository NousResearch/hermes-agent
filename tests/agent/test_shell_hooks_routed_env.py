"""A shell hook that runs for a routed profile does not inherit the launch profile's ``.env``."""

import json
import sys

import pytest

from agent.shell_hooks import ShellHookSpec
from agent.shell_hooks.spawn import spawn_hook
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def _hook_env(tmp_path, names) -> dict:
    script = tmp_path / "dump_env.py"
    script.write_text(
        f"import json, os\nprint(json.dumps({{name: os.environ.get(name) for name in {list(names)!r}}}))\n",
        encoding="utf-8")
    spec = ShellHookSpec(event="pre_tool_call", command=f"{sys.executable} {script}")
    result = spawn_hook(spec, "{}")
    assert result["error"] is None and result["returncode"] == 0, result
    return json.loads(result["stdout"])


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """A process launched for one profile, whose ``.env`` put a value of its own in the process env."""
    home = tmp_path / ".hermes"
    (home / "profiles" / "other").mkdir(parents=True)
    (home / ".env").write_text("LAUNCH_PROFILE_SETTING=launch-value\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("LAUNCH_PROFILE_SETTING", "launch-value")
    return home


@pytest.mark.platforms("posix")
def test_a_routed_profiles_hook_does_not_see_the_launch_profiles_dotenv(launch, tmp_path):
    other = launch / "profiles" / "other"
    token = set_hermes_home_override(str(other))
    try:
        seen = _hook_env(tmp_path, ["LAUNCH_PROFILE_SETTING", "HERMES_HOME"])
    finally:
        reset_hermes_home_override(token)

    assert seen == {"LAUNCH_PROFILE_SETTING": None, "HERMES_HOME": str(other)}


@pytest.mark.platforms("posix")
def test_the_launch_profiles_own_hook_keeps_its_dotenv(launch, tmp_path):
    assert _hook_env(tmp_path, ["LAUNCH_PROFILE_SETTING"]) == {"LAUNCH_PROFILE_SETTING": "launch-value"}
