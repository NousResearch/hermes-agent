"""What the Desktop app supplies to a remote agent's commands on the user's computer (electron/user-device/executor.ts)."""
import shlex
import subprocess
from unittest.mock import Mock

import pytest

from terminal_backends.device import DeviceEnvironment
from terminal_backends.environment_output import _ThreadedProcessHandle
from tools.builtin.files.operations import ShellFileOperations

pytestmark = pytest.mark.platforms("posix")  # real bash children, like the app's executor


class _Device(DeviceEnvironment):
    """Runs each script here, with the prelude the app puts in front of it."""

    prelude = ""
    path = "/usr/bin:/bin"

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        def run():
            ran = subprocess.run(["bash", "-c", self.prelude + cmd_string], input=stdin_data or "", text=True, encoding="utf-8",
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60, check=False,
                                 env={"PATH": self.path, "HOME": self.cwd})
            return ran.stdout, ran.returncode
        return _ThreadedProcessHandle(run)


def _device(tmp_path):
    route = Mock(descriptor={"os": "linux", "cwd": str(tmp_path), "temp_dir": str(tmp_path)})
    return _Device(route, cwd=str(tmp_path), timeout=60)


def test_a_tool_the_app_gains_mid_chat_works_in_that_chat(tmp_path):
    env = _device(tmp_path)
    assert env.execute("new-tool")["returncode"] == 127

    tool = tmp_path / "tools with space" / "new-tool"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\necho works\n", encoding="utf-8")
    tool.chmod(0o755)
    env.prelude = f"_hermes_device_tools() {{ PATH={shlex.quote(str(tool.parent))}:$PATH; }}\n_hermes_device_tools\n"
    # The saved PATH predates the tool; the app's function runs again after it is restored.
    assert env.execute("bash -c new-tool")["output"].strip() == "works"


@pytest.mark.parametrize("placeholder", [False, True])
def test_deleting_a_file_works_on_a_computer_without_python(tmp_path, placeholder):
    env = _device(tmp_path)
    bare = tmp_path / "bin"
    bare.mkdir()
    for name in ("rm", "base64", "mktemp", "mv", "awk", "grep", "cat", "wc"):
        found = subprocess.run(["bash", "-c", f"type -P {name}"], capture_output=True, encoding="utf-8", check=False).stdout.strip()
        (bare / name).symlink_to(found)
    for name in ("python3", "python") if placeholder else ():  # the Microsoft Store's
        (bare / name).write_text("#!/bin/bash\necho 'Python was not found; run without arguments'\nexit 49\n", encoding="utf-8")
        (bare / name).chmod(0o755)
    env.execute(f"export PATH={shlex.quote(str(bare))}")
    files = ShellFileOperations(env)
    doomed, kept = tmp_path / "it's doomed.txt", tmp_path / "folder"
    doomed.write_text("bye", encoding="utf-8")
    kept.mkdir()

    assert files.delete_file(str(doomed)).error is None
    assert not doomed.exists()
    assert "is a directory" in files.delete_file(str(kept)).error
    assert kept.is_dir()
